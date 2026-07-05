# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause
"""
Implement Dominance-Fronter-based SSA by Choi et al described in Inria SSA book

References:

- Static Single Assignment Book by Inria
  http://ssabook.gforge.inria.fr/latest/book.pdf
- Choi et al. Incremental computation of static single assignment form.
"""

import logging
import operator
import warnings
from functools import reduce
from copy import copy
from collections import defaultdict

from numba_cuda_mlir.numba_cuda import config
from numba_cuda_mlir.numba_cuda.core import ir
from numba_cuda_mlir.numba_cuda.core import errors
from numba_cuda_mlir.numba_cuda.core import ir_utils
from numba_cuda_mlir.numba_cuda.utils import _lazy_pformat
from numba_cuda_mlir.numba_cuda.core.analysis import compute_cfg_from_blocks


_logger = logging.getLogger(__name__)


def reconstruct_ssa(func_ir):
    """Apply SSA reconstruction algorithm on the given IR.

    Produces minimal SSA using Choi et al algorithm.
    """
    func_ir.blocks = _run_ssa(func_ir.blocks)

    return func_ir


class _CacheListVars:
    def __init__(self):
        self._saved = {}

    def get(self, inst):
        got = self._saved.get(inst)
        if got is None:
            self._saved[inst] = got = inst.list_vars()
        return got


def _run_ssa(blocks):
    """Run SSA reconstruction on IR blocks of a function."""
    if not blocks:
        # Empty blocks?
        return {}
    # Run CFG on the blocks
    cfg = compute_cfg_from_blocks(blocks)
    df_plus = _iterated_domfronts(cfg)
    # Find SSA violators
    violators, defs, uses = _find_defs_violators(blocks, cfg)
    # Make cache for .list_vars()
    cache_list_vars = _CacheListVars()

    # Process one SSA-violating variable at a time
    for varname in violators:
        _logger.debug(
            "Fix SSA violator on var %s",
            varname,
        )
        # Only blocks that define or use the variable are visited;
        # other blocks pass through by reference. The label sets stay
        # valid across both passes: renames touch only this variable
        # and phi nodes introduce fresh names. The fix pass uses the
        # union of use and def blocks, otherwise the RHS of an
        # assignment to itself (e.g. ``x = x + 1``) is excluded.
        def_labels = {label for _assign, label in defs[varname]}
        use_labels = uses[varname] | def_labels
        # Fix up the LHS
        # Put fresh variables for all assignments to the variable
        blocks, defmap = _fresh_vars(blocks, varname, def_labels)
        _logger.debug("Replaced assignments: %s", _lazy_pformat(defmap))
        # Fix up the RHS
        # Re-associate the variable uses with the reaching definition
        blocks = _fix_ssa_vars(
            blocks, varname, defmap, cfg, df_plus, cache_list_vars, use_labels
        )

    # Post-condition checks.
    # CFG invariant
    cfg_post = compute_cfg_from_blocks(blocks)
    if cfg_post != cfg:
        raise errors.CompilerError("CFG mutated in SSA pass")
    return blocks


def _fix_ssa_vars(blocks, varname, defmap, cfg, df_plus, cache_list_vars, use_labels):
    """Rewrite all uses to ``varname`` given the definition map"""
    states = _make_states(blocks)
    states["varname"] = varname
    states["defmap"] = defmap
    states["phimap"] = phimap = defaultdict(list)
    states["cfg"] = cfg
    states["phi_locations"] = _compute_phi_locations(df_plus, defmap)
    newblocks = _run_block_rewrite(
        blocks, states, _FixSSAVars(cache_list_vars), use_labels
    )
    # insert phi nodes
    for label, philist in phimap.items():
        curblk = newblocks[label]
        # Prepend PHI nodes to the block. Build a fresh block rather
        # than mutating in place: phi locations include pass-through
        # blocks, and input block objects must never be mutated.
        newblk = ir.Block(scope=curblk.scope, loc=curblk.loc)
        newblk.body = philist + curblk.body
        newblocks[label] = newblk
    return newblocks


def _iterated_domfronts(cfg):
    """Compute the iterated dominance frontiers (DF+ in literatures).

    Returns a dictionary which maps block label to the set of labels of its
    iterated dominance frontiers.
    """
    domfronts = {k: set(vs) for k, vs in cfg.dominance_frontier().items()}
    keep_going = True
    while keep_going:
        keep_going = False
        for vs in domfronts.values():
            inner = reduce(operator.or_, map(domfronts.__getitem__, vs), set())
            if inner.difference(vs):
                vs |= inner
                keep_going = True
    return domfronts


def _compute_phi_locations(iterated_df, defmap):
    # See basic algorithm in Ch 4.1 in Inria SSA Book
    # Compute DF+(defs)
    # DF of all DFs is the union of all DFs
    phi_locations = set()
    for deflabel, defstmts in defmap.items():
        if defstmts:
            phi_locations |= iterated_df[deflabel]
    return phi_locations


def _fresh_vars(blocks, varname, def_labels):
    """Rewrite to put fresh variable names"""
    states = _make_states(blocks)
    states["varname"] = varname
    states["defmap"] = defmap = defaultdict(list)
    newblocks = _run_block_rewrite(blocks, states, _FreshVarHandler(), def_labels)
    return newblocks, defmap


def _get_scope(blocks):
    first, *_ = blocks.values()
    return first.scope


def _find_defs_violators(blocks, cfg):
    """
    Returns
    -------
    res : Tuple[Dict[str, None], Mapping, Mapping]
        The SSA violators in a dictionary of variable names, the
        per-variable definition map (name -> [(assign, label)]) and the
        per-variable use-block map (name -> {label}).
    """
    defs = defaultdict(list)
    uses = defaultdict(set)
    states = dict(defs=defs, uses=uses)
    _run_block_analysis(blocks, states, _GatherDefsHandler())
    _logger.debug("defs %s", _lazy_pformat(defs))
    # Gather violators by number of definitions.
    # The violators are added by the order that they are seen and the algorithm
    # scan from the first to the last basic-block as they occur in bytecode.
    violators = {k: None for k, vs in defs.items() if len(vs) > 1}
    # Gather violators by uses not dominated by the one def
    enter, leave = _dominator_tree_intervals(cfg)
    for k, use_blocks in uses.items():
        if k not in violators:
            def_labels = [label for _assign, label in defs[k] if label in enter]
            for label in use_blocks:
                use_enter = enter[label]
                if not any(enter[d] <= use_enter < leave[d] for d in def_labels):
                    violators[k] = None
                    break
    _logger.debug("SSA violators %s", _lazy_pformat(list(violators)))
    return violators, defs, uses


def _dominator_tree_intervals(cfg):
    """Return ``(enter, leave)``: ``a`` dominates ``b`` iff ``enter[a] <= enter[b] < leave[a]``."""
    domtree = cfg.dominator_tree()
    enter = {}
    leave = {}
    counter = 0
    stack = [(cfg.entry_point(), False)]
    while stack:
        node, done = stack.pop()
        if done:
            leave[node] = counter
            continue
        enter[node] = counter
        counter += 1
        stack.append((node, True))
        stack.extend((child, False) for child in domtree[node])
    return enter, leave


def _run_block_analysis(blocks, states, handler):
    for label, blk in blocks.items():
        _logger.debug("==== SSA block analysis pass on %s", label)
        states["label"] = label
        for _ in _run_ssa_block_pass(states, blk, handler):
            pass


def _run_block_rewrite(blocks, states, handler, relevant_labels=None):
    newblocks = {}
    for label, blk in blocks.items():
        if relevant_labels is not None and label not in relevant_labels:
            # The handler can only change statements that mention the
            # variable being processed, so blocks without a def/use
            # of it pass through unchanged.
            newblocks[label] = blk
            continue
        _logger.debug("==== SSA block rewrite pass on %s", label)
        newblk = ir.Block(scope=blk.scope, loc=blk.loc)

        newbody = []
        states["label"] = label
        states["block"] = blk
        for stmt in _run_ssa_block_pass(states, blk, handler):
            assert stmt is not None
            newbody.append(stmt)
        newblk.body = newbody
        newblocks[label] = newblk
    return newblocks


def _make_states(blocks):
    return dict(
        scope=_get_scope(blocks),
    )


def _run_ssa_block_pass(states, blk, handler):
    _logger.debug("Running %s", handler)
    for stmt in blk.body:
        _logger.debug("on stmt: %s", stmt)
        if isinstance(stmt, ir.Assign):
            ret = handler.on_assign(states, stmt)
        else:
            ret = handler.on_other(states, stmt)
        if ret is not stmt and ret is not None:
            _logger.debug("replaced with: %s", ret)
        yield ret


class _BaseHandler:
    """A base handler for all the passes used here for the SSA algorithm."""

    def on_assign(self, states, assign):
        """
        Called when the pass sees an ``ir.Assign``.

        Subclasses should override this for custom behavior

        Parameters
        -----------
        states : dict
        assign : numba.ir.Assign

        Returns
        -------
        stmt : numba.ir.Assign or None
            For rewrite passes, the return value is used as the replacement
            for the given statement.
        """

    def on_other(self, states, stmt):
        """
        Called when the pass sees an ``ir.Stmt`` that's not an assignment.

        Subclasses should override this for custom behavior

        Parameters
        -----------
        states : dict
        assign : numba.ir.Stmt

        Returns
        -------
        stmt : numba.ir.Stmt or None
            For rewrite passes, the return value is used as the replacement
            for the given statement.
        """


class _GatherDefsHandler(_BaseHandler):
    """Find all defs and uses of variable in each block

    ``states["label"]`` is a int; label of the current block
    ``states["defs"]`` is a Mapping[str, List[Tuple[ir.Assign, int]]]:
        - a mapping of the name of the assignee variable to the assignment
          IR node and the block label.
    ``states["uses"]`` is a Mapping[Set[int]]
    """

    def on_assign(self, states, assign):
        # keep track of assignment and the block
        states["defs"][assign.target.name].append((assign, states["label"]))
        # keep track of uses
        for var in assign.list_vars():
            k = var.name
            if k != assign.target.name:
                states["uses"][k].add(states["label"])

    def on_other(self, states, stmt):
        # keep track of uses
        for var in stmt.list_vars():
            k = var.name
            states["uses"][k].add(states["label"])


class UndefinedVariable:
    def __init__(self):
        raise NotImplementedError("Not intended for instantiation")

    target = ir.UNDEFINED


class _FreshVarHandler(_BaseHandler):
    """Replaces assignment target with new fresh variables."""

    def on_assign(self, states, assign):
        if assign.target.name == states["varname"]:
            scope = states["scope"]
            defmap = states["defmap"]
            # Allow first assignment to retain the name
            if len(defmap) == 0:
                newtarget = assign.target
                _logger.debug("first assign: %s", newtarget)
                if newtarget.name not in scope.localvars:
                    wmsg = f"variable {newtarget.name!r} is not in scope."
                    warnings.warn(errors.NumbaIRAssumptionWarning(wmsg, loc=assign.loc))
            else:
                newtarget = scope.redefine(assign.target.name, loc=assign.loc)
            assign = ir.Assign(target=newtarget, value=assign.value, loc=assign.loc)
            defmap[states["label"]].append(assign)
        return assign

    def on_other(self, states, stmt):
        return stmt


class _FixSSAVars(_BaseHandler):
    """Replace variable uses in IR nodes to the correct reaching variable
    and introduce Phi nodes if necessary. This class contains the core of
    the SSA reconstruction algorithm.

    See Ch 5 of the Inria SSA book for reference. The method names used here
    are similar to the names used in the pseudocode in the book.
    """

    def __init__(self, cache_list_vars):
        self._cache_list_vars = cache_list_vars

    def on_assign(self, states, assign):
        rhs = assign.value
        if isinstance(rhs, ir.Inst):
            newdef = self._fix_var(
                states,
                assign,
                self._cache_list_vars.get(assign.value),
            )
            # Has a replacement that is not the current variable
            if newdef is not None and newdef.target is not ir.UNDEFINED:
                if states["varname"] != newdef.target.name:
                    replmap = {states["varname"]: newdef.target}
                    rhs = copy(rhs)

                    ir_utils.replace_vars_inner(rhs, replmap)
                    return ir.Assign(
                        target=assign.target,
                        value=rhs,
                        loc=assign.loc,
                    )
        elif isinstance(rhs, ir.Var):
            newdef = self._fix_var(states, assign, [rhs])
            # Has a replacement that is not the current variable
            if newdef is not None and newdef.target is not ir.UNDEFINED:
                if states["varname"] != newdef.target.name:
                    return ir.Assign(
                        target=assign.target,
                        value=newdef.target,
                        loc=assign.loc,
                    )

        return assign

    def on_other(self, states, stmt):
        newdef = self._fix_var(
            states,
            stmt,
            self._cache_list_vars.get(stmt),
        )
        if newdef is not None and newdef.target is not ir.UNDEFINED:
            if states["varname"] != newdef.target.name:
                replmap = {states["varname"]: newdef.target}
                stmt = copy(stmt)
                ir_utils.replace_vars_stmt(stmt, replmap)
        return stmt

    def _fix_var(self, states, stmt, used_vars):
        """Fix all variable uses in ``used_vars``."""
        varnames = [k.name for k in used_vars]
        phivar = states["varname"]
        if phivar in varnames:
            return self._find_def(states, stmt)

    def _find_def(self, states, stmt):
        """Find definition of ``stmt`` for the statement ``stmt``"""
        _logger.debug("find_def var=%r stmt=%s", states["varname"], stmt)
        selected_def = None
        label = states["label"]
        local_defs = states["defmap"][label]
        local_phis = states["phimap"][label]
        block = states["block"]

        cur_pos = self._stmt_index(stmt, block)
        for defstmt in reversed(local_defs):
            # Phi nodes have no index
            def_pos = self._stmt_index(defstmt, block, stop=cur_pos)
            if def_pos < cur_pos:
                selected_def = defstmt
                break
            # Maybe it's a PHI
            elif defstmt in local_phis:
                selected_def = local_phis[-1]
                break

        if selected_def is None:
            selected_def = self._find_def_from_top(
                states,
                label,
                loc=stmt.loc,
            )
        return selected_def

    def _find_def_from_top(self, states, label, loc):
        """Find definition reaching the top of the block at ``label``,
        inserting phi nodes where necessary.

        Runs on an explicit worklist so the search depth does not grow
        with the CFG. Each ``pending`` item is a ``(phinode, pred, loc)``
        triple whose resolved incoming definition is appended to
        ``phinode``; predecessors are pushed in reverse so phi nodes are
        created, and fresh variables numbered, in depth-first order.
        """
        pending = []
        result = self._walk_def_chain(states, label, loc, True, pending)
        while pending:
            phinode, pred, philoc = pending.pop()
            incoming_def = self._walk_def_chain(
                states,
                pred,
                philoc,
                False,
                pending,
            )
            _logger.debug("incoming_def %s", incoming_def)
            phinode.value.incoming_values.append(incoming_def.target)
            phinode.value.incoming_blocks.append(pred)
        return result

    def _walk_def_chain(self, states, label, loc, from_top, pending):
        """Walk a single def-search chain.

        Alternates between the *from_bottom* step (take the last
        definition in the block, if any) and the *from_top* step (insert
        a phi node, or hop to the immediate dominator).  A phi node is
        registered in ``defmap`` before its predecessors are resolved,
        so a chain revisiting the block terminates there; resolution of
        the phi's incoming values is deferred onto ``pending``.
        """
        cfg = states["cfg"]
        defmap = states["defmap"]
        phimap = states["phimap"]
        phi_locations = states["phi_locations"]

        while True:
            if not from_top:
                _logger.debug("find_def_from_bottom label %r", label)
                defs = defmap[label]
                if defs:
                    return defs[-1]
                from_top = True

            _logger.debug("find_def_from_top label %r", label)
            if label in phi_locations:
                scope = states["scope"]
                loc = states["block"].loc
                # fresh variable
                freshvar = scope.redefine(states["varname"], loc=loc)
                # insert phi
                phinode = ir.Assign(
                    target=freshvar,
                    value=ir.Expr.phi(loc=loc),
                    loc=loc,
                )
                _logger.debug("insert phi node %s at %s", phinode, label)
                defmap[label].insert(0, phinode)
                phimap[label].append(phinode)
                # Defer the search for the phi's incoming values;
                # reversed so they resolve in predecessor order.
                preds = [pred for pred, _ in cfg.predecessors(label)]
                for pred in reversed(preds):
                    pending.append((phinode, pred, loc))
                return phinode
            else:
                idom = cfg.immediate_dominators()[label]
                if idom == label:
                    # We have searched to the top of the idom tree.
                    # Since we still cannot find a definition,
                    # we will warn.
                    _warn_about_uninitialized_variable(states["varname"], loc)
                    return UndefinedVariable
                _logger.debug("idom %s from label %s", idom, label)
                label = idom
                from_top = False

    def _stmt_index(self, defstmt, block, stop=-1):
        """Find the positional index of the statement at ``block``.

        Assumptions:
        - no two statements can point to the same object.
        """
        # Compare using id() as IR node equality is for semantic equivalence
        # opposed to direct equality (the location and scope are not considered
        # as part of the equality measure, this is important here).
        for i in range(len(block.body))[:stop]:
            if block.body[i] is defstmt:
                return i
        return len(block.body)


def _warn_about_uninitialized_variable(varname, loc):
    if config.ALWAYS_WARN_UNINIT_VAR:
        warnings.warn(
            errors.NumbaWarning(f"Detected uninitialized variable {varname}", loc=loc),
        )
