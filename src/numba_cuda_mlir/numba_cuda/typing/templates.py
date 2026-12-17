# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

"""
Define typing templates
"""

from abc import ABC, abstractmethod
import functools
import sys
import inspect
import os.path
import threading
from collections import namedtuple
from collections.abc import Sequence
from types import MethodType, FunctionType, MappingProxyType

from numba_cuda_mlir import numba_cuda
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.core.errors import (
    ArgumentBindingError,
    TypingError,
    InternalError,
)
from numba_cuda_mlir.numba_cuda.core.options import InlineOptions

from numba_cuda_mlir.numba_cuda import utils
from numba_cuda_mlir.numba_cuda.core import targetconfig

# info store for inliner callback functions e.g. cost model
_inline_info = namedtuple("inline_info", "func_ir typemap calltypes signature")


class Signature:
    """
    The signature of a function call or operation, i.e. its argument types
    and return type.
    """

    # XXX Perhaps the signature should be a BoundArguments, instead
    # of separate args and pysig...
    __slots__ = "_return_type", "_args", "_recvr", "_pysig"

    def __init__(self, return_type, args, recvr, pysig=None):
        if isinstance(args, list):
            args = tuple(args)
        self._return_type = return_type
        self._args = args
        self._recvr = recvr
        self._pysig = pysig

    @property
    def return_type(self):
        return self._return_type

    @property
    def args(self):
        return self._args

    @property
    def recvr(self):
        return self._recvr

    @property
    def pysig(self):
        return self._pysig

    def replace(self, **kwargs):
        """Copy and replace the given attributes provided as keyword arguments.
        Returns an updated copy.
        """
        curstate = dict(
            return_type=self.return_type,
            args=self.args,
            recvr=self.recvr,
            pysig=self.pysig,
        )
        curstate.update(kwargs)
        return Signature(**curstate)

    def __getstate__(self):
        """
        Needed because of __slots__.
        """
        return self._return_type, self._args, self._recvr, self._pysig

    def __setstate__(self, state):
        """
        Needed because of __slots__.
        """
        self._return_type, self._args, self._recvr, self._pysig = state

    def __hash__(self):
        return hash((self.args, self.return_type))

    def __eq__(self, other):
        if isinstance(other, Signature):
            return (
                self.args == other.args
                and self.return_type == other.return_type
                and self.recvr == other.recvr
                and self.pysig == other.pysig
            )

    def __ne__(self, other):
        return not (self == other)

    def __repr__(self):
        return "%s -> %s" % (self.args, self.return_type)

    @property
    def is_method(self):
        """
        Whether this signature represents a bound method or a regular
        function.
        """
        return self.recvr is not None

    def as_method(self):
        """
        Convert this signature to a bound method signature.
        """
        if self.recvr is not None:
            return self
        sig = signature(self.return_type, *self.args[1:], recvr=self.args[0])

        # Adjust the python signature
        params = list(self.pysig.parameters.values())[1:]
        sig = sig.replace(
            pysig=utils.pySignature(
                parameters=params,
                return_annotation=self.pysig.return_annotation,
            ),
        )
        return sig

    def as_function(self):
        """
        Convert this signature to a regular function signature.
        """
        if self.recvr is None:
            return self
        sig = signature(self.return_type, *((self.recvr,) + self.args))
        return sig

    def as_type(self):
        """
        Convert this signature to a first-class function type.
        """
        return types.FunctionType(self)

    def __unliteral__(self):
        return signature(types.unliteral(self.return_type), *map(types.unliteral, self.args))

    def dump(self, tab=""):
        c = self.as_type()._code
        print(f"{tab}DUMP {type(self).__name__} [type code: {c}]")
        print(f"{tab}  Argument types:")
        for a in self.args:
            a.dump(tab=tab + "  | ")
        print(f"{tab}  Return type:")
        self.return_type.dump(tab=tab + "  | ")
        print(f"{tab}END DUMP")

    def is_precise(self):
        for atype in self.args:
            if not atype.is_precise():
                return False
        return self.return_type.is_precise()


def make_concrete_template(name, key, signatures):
    baseclasses = (ConcreteTemplate,)
    gvars = dict(key=key, cases=list(signatures))
    return type(name, baseclasses, gvars)


def make_callable_template(key, typer, recvr=None):
    """
    Create a callable template with the given key and typer function.
    """

    def generic(self):
        return typer

    name = "%s_CallableTemplate" % (key,)
    bases = (CallableTemplate,)
    class_dict = dict(key=key, generic=generic, recvr=recvr)
    return type(name, bases, class_dict)


def signature(return_type, *args, **kws):
    recvr = kws.pop("recvr", None)
    assert not kws
    return Signature(return_type, args, recvr=recvr)


def fold_arguments(
    pysig,
    args,
    kws,
    normal_handler,
    default_handler,
    stararg_handler,
    starkwarg_handler=None,
    *,
    name=None,
    loc=None,
):
    """
    Given the signature *pysig*, explicit *args* and *kws*, resolve
    omitted arguments and keyword arguments. A tuple of positional
    arguments is returned.
    Various handlers allow to process arguments:
    - normal_handler(index, param, value) is called for normal arguments
    - default_handler(index, param, default) is called for omitted arguments
    - stararg_handler(index, param, values) is called for a "*args" argument
    - starkwarg_handler(index, param, values) is called for a "**kwargs"
      argument, with the name-to-value dict of the keywords it collects
    If the arguments do not bind, an ArgumentBindingError is raised; given the
    callee's *name*, its message is Python's, and *loc* is the call's location.
    """
    if isinstance(kws, Sequence):
        # Normalize dict kws
        kws = dict(kws)

    # now bind
    try:
        ba = pysig.bind(*args, **kws)
    except TypeError as e:
        # The binding attempt can raise if the args don't match up, this needs
        # to be converted to a TypingError so that e.g. partial type inference
        # doesn't just halt. It stays a TypeError, as in Python.
        if name is None:
            msg = (
                f"Cannot bind 'args={args} kws={kws}' to "
                f"signature '{pysig}' due to \"{type(e).__name__}: {e}\"."
            )
        else:
            msg = f"{name}() {e}"
        raise ArgumentBindingError(msg, loc=loc)
    for i, param in enumerate(pysig.parameters.values()):
        name = param.name
        default = param.default
        if param.kind == param.VAR_POSITIONAL:
            # stararg may be omitted, in which case its "default" value
            # is simply the empty tuple
            if name in ba.arguments:
                argval = ba.arguments[name]
                # NOTE: avoid wrapping the tuple type for stararg in another
                #       tuple.
                if len(argval) == 1 and isinstance(
                    argval[0], (types.StarArgTuple, types.StarArgUniTuple)
                ):
                    argval = tuple(argval[0])
            else:
                argval = ()
            out = stararg_handler(i, param, argval)

            ba.arguments[name] = out
        elif param.kind == param.VAR_KEYWORD:
            if starkwarg_handler is None:
                raise TypingError(
                    f"The use of VAR_KEYWORD (e.g. **kwargs) is unsupported here. "
                    f"(offending argument name is '{param}')"
                )
            # Like a stararg, an omitted "**kwargs" is simply empty.
            ba.arguments[name] = starkwarg_handler(i, param, ba.arguments.get(name, {}))
        elif name in ba.arguments:
            # Non-stararg, present
            ba.arguments[name] = normal_handler(i, param, ba.arguments[name])
        else:
            # Non-stararg, omitted
            assert default is not param.empty
            ba.arguments[name] = default_handler(i, param, default)
    # Collect args in the right order
    args = tuple(ba.arguments[param.name] for param in pysig.parameters.values())
    return args


class FunctionTemplate(ABC):
    # Set to true to disable unsafe cast.
    # subclass overide-able
    unsafe_casting = True
    # Set to true to require exact match without casting.
    # subclass overide-able
    exact_match_required = False
    # Set to true to prefer literal arguments.
    # Useful for definitions that specialize on literal but also support
    # non-literals.
    # subclass overide-able
    prefer_literal = False
    # metadata
    metadata = {}

    def __init__(self, context):
        self.context = context

    def _select(self, cases, args, kws):
        options = {
            "unsafe_casting": self.unsafe_casting,
            "exact_match_required": self.exact_match_required,
        }
        selected = self.context.resolve_overload(self.key, cases, args, kws, **options)
        return selected

    def get_impl_key(self, sig):
        """
        Return the key for looking up the implementation for the given
        signature on the target context.
        """
        # Lookup the key on the class, to avoid binding it with `self`.
        key = type(self).key
        # On Python 2, we must also take care about unbound methods
        if isinstance(key, MethodType):
            assert key.im_self is None
            key = key.im_func
        return key

    @classmethod
    def get_source_code_info(cls, impl):
        """
        Gets the source information about function impl.
        Returns:

        code - str: source code as a string
        firstlineno - int: the first line number of the function impl
        path - str: the path to file containing impl

        if any of the above are not available something generic is returned
        """
        try:
            code, firstlineno = inspect.getsourcelines(impl)
        except OSError:  # missing source, probably a string
            code = "None available (built from string?)"
            firstlineno = 0
        path = inspect.getsourcefile(impl)
        if path is None:
            path = "<unknown> (built from string?)"
        return code, firstlineno, path

    @abstractmethod
    def get_template_info(self):
        """
        Returns a dictionary with information specific to the template that will
        govern how error messages are displayed to users. The dictionary must
        be of the form:
        info = {
            'kind': "unknown", # str: The kind of template, e.g. "Overload"
            'name': "unknown", # str: The name of the source function
            'sig': "unknown",  # str: The signature(s) of the source function
            'filename': "unknown", # str: The filename of the source function
            'lines': ("start", "end"), # tuple(int, int): The start and
                                         end line of the source function.
            'docstring': "unknown" # str: The docstring of the source function
        }
        """
        pass

    def __str__(self):
        info = self.get_template_info()
        srcinfo = f"{info['filename']}:{info['lines'][0]}"
        return f"<{self.__class__.__name__} {srcinfo}>"

    __repr__ = __str__


class AbstractTemplate(FunctionTemplate):
    """
    Defines method ``generic(self, args, kws)`` which compute a possible
    signature base on input types.  The signature does not have to match the
    input types. It is compared against the input types afterwards.
    """

    def apply(self, args, kws):
        generic = self.generic
        sig = generic(args, kws)
        # Enforce that *generic()* must return None or Signature
        if sig is not None:
            if not isinstance(sig, Signature):
                raise AssertionError(
                    "generic() must return a Signature or None. {} returned {}".format(
                        generic, type(sig)
                    ),
                )

        # Unpack optional type if no matching signature
        if not sig and any(isinstance(x, types.Optional) for x in args):

            def unpack_opt(x):
                if isinstance(x, types.Optional):
                    return x.type
                else:
                    return x

            args = list(map(unpack_opt, args))
            assert not kws  # Not supported yet
            sig = generic(args, kws)

        return sig

    def get_template_info(self):
        impl = self.generic
        basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))

        code, firstlineno, path = self.get_source_code_info(impl)
        sig = str(utils.pysignature(impl))
        info = {
            "kind": "overload",
            "name": getattr(impl, "__qualname__", impl.__name__),
            "sig": sig,
            "filename": utils.safe_relpath(path, start=basepath),
            "lines": (firstlineno, firstlineno + len(code) - 1),
            "docstring": impl.__doc__,
        }
        return info


class CallableTemplate(FunctionTemplate):
    """
    Base class for a template defining a ``generic(self)`` method
    returning a callable to be called with the actual ``*args`` and
    ``**kwargs`` representing the call signature.  The callable has
    to return a return type, a full signature, or None.  The signature
    does not have to match the input types. It is compared against the
    input types afterwards.
    """

    recvr = None

    def apply(self, args, kws):
        generic = self.generic
        typer = generic()
        match_sig = inspect.signature(typer)
        try:
            match_sig.bind(*args, **kws)
        except TypeError as e:
            # bind failed, raise, if there's a
            # ValueError then there's likely unrecoverable
            # problems
            raise TypingError(str(e)) from e

        sig = typer(*args, **kws)

        # Unpack optional type if no matching signature
        if sig is None:
            if any(isinstance(x, types.Optional) for x in args):

                def unpack_opt(x):
                    if isinstance(x, types.Optional):
                        return x.type
                    else:
                        return x

                args = list(map(unpack_opt, args))
                sig = typer(*args, **kws)
            if sig is None:
                return

        # Get the pysig
        try:
            pysig = typer.pysig
        except AttributeError:
            pysig = utils.pysignature(typer)

        # Fold any keyword arguments
        bound = pysig.bind(*args, **kws)
        if bound.kwargs:
            raise TypingError("unsupported call signature")
        if not isinstance(sig, Signature):
            # If not a signature, `sig` is assumed to be the return type
            if not isinstance(sig, types.Type):
                raise TypeError("invalid return type for callable template: got %r" % (sig,))
            sig = signature(sig, *bound.args)
        if self.recvr is not None:
            sig = sig.replace(recvr=self.recvr)
        # Hack any omitted parameters out of the typer's pysig,
        # as lowering expects an exact match between formal signature
        # and actual args.
        if len(bound.args) < len(pysig.parameters):
            parameters = list(pysig.parameters.values())[: len(bound.args)]
            pysig = pysig.replace(parameters=parameters)
        sig = sig.replace(pysig=pysig)
        cases = [sig]
        return self._select(cases, bound.args, bound.kwargs)

    def get_template_info(self):
        impl = self.generic
        basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))
        code, firstlineno, path = self.get_source_code_info(impl)
        sig = str(utils.pysignature(impl))
        info = {
            "kind": "overload",
            "name": getattr(
                self.key,
                "__name__",
                getattr(impl, "__qualname__", impl.__name__),
            ),
            "sig": sig,
            "filename": utils.safe_relpath(path, start=basepath),
            "lines": (firstlineno, firstlineno + len(code) - 1),
            "docstring": impl.__doc__,
        }
        return info


class ConcreteTemplate(FunctionTemplate):
    """
    Defines attributes "cases" as a list of signature to match against the
    given input types.
    """

    def apply(self, args, kws):
        cases = self.cases
        return self._select(cases, args, kws)

    def get_template_info(self):
        import operator

        name = getattr(self.key, "__name__", "unknown")
        op_func = getattr(operator, name, None)

        kind = "Type restricted function"
        if op_func is not None:
            if self.key is op_func:
                kind = "operator overload"
        info = {
            "kind": kind,
            "name": name,
            "sig": "unknown",
            "filename": "unknown",
            "lines": ("unknown", "unknown"),
            "docstring": "unknown",
        }
        return info


class _EmptyImplementationEntry(InternalError):
    def __init__(self, reason):
        super().__init__(
            "_EmptyImplementationEntry({!r})".format(reason),
        )


@functools.lru_cache(maxsize=None)
def _recording_flags_class(cls):
    """Subclass of *cls* whose option reads are recorded and whose writes raise."""

    def _quiet(meth):
        # __eq__/__hash__ read every option; recording those would widen every key.
        def wrapper(self, *a, **k):
            prev = self._rec_on
            self._rec_on = False
            try:
                return meth(self, *a, **k)
            finally:
                self._rec_on = prev

        return wrapper

    def __init__(self, copy_from=None):
        # copy() must keep recording into the same set.
        inherited = getattr(copy_from, "_seen", None)
        self._seen = set() if inherited is None else inherited
        self._rec_on = getattr(copy_from, "_rec_on", False)
        cls.__init__(self, copy_from)

    sub = type(
        "Recording" + cls.__name__,
        (cls,),
        {"__slots__": ("_seen", "_rec_on"), "__init__": __init__},
    )

    def _read_only(name):
        def blocked(self, *a, **k):
            raise TypingError(
                f"compiler option {name!r} is read-only during type inference; "
                "an overload implementation function cannot change it"
            )

        return blocked

    # The metaclass installs plain properties at class creation; override them after.
    for name in cls.options:
        parent = getattr(cls, name)

        def getter(self, _name=name, _parent=parent):
            if self._rec_on:
                self._seen.add(_name)
            return _parent.fget(self)

        setattr(sub, name, property(getter, _read_only(name), _read_only(name)))

    def discard(self, name):
        _read_only(name)(self)

    # is_set() reads _values directly and bypasses the getters; its answer is set-ness,
    # not the value, so it is recorded as a distinct kind of read.
    def is_set(self, name):
        if self._rec_on:
            self._seen.add(("is_set", name))
        return cls.is_set(self, name)

    sub.discard = discard
    sub.is_set = is_set
    sub.__eq__ = _quiet(cls.__eq__)
    sub.__hash__ = _quiet(cls.__hash__)
    return sub


def _run_recording_flag_reads(func, args, kws):
    """Call *func* with recording flags on the ConfigStack; return ``(result, names read)``."""
    stack = targetconfig.ConfigStack()
    real = stack.top()
    proxy = _recording_flags_class(type(real))(copy_from=real)
    proxy._rec_on = True
    try:
        with stack.enter(proxy):
            result = func(*args, **kws)
    finally:
        proxy._rec_on = False
    return result, frozenset(proxy._seen)


def _read_flag(flags, read):
    """What *read* -- an option name, or ``("is_set", name)`` -- yields on *flags*."""
    # repr(): some option values (e.g. nvvm_options) are unhashable.
    if isinstance(read, tuple):
        return repr(flags.is_set(read[1]))
    return repr(getattr(flags, read, None))


def _record_flag_reads(flags, reads):
    """The ``(read, repr(result))`` pairs of *reads* on *flags*, as a hashable key."""
    return tuple(sorted(((read, _read_flag(flags, read)) for read in reads), key=str))


def _flags_match_reads(flags, reads):
    """Whether every recorded ``(read, repr(result))`` pair in *reads* holds on *flags*."""
    return all(_read_flag(flags, read) == value for read, value in reads)


def _spread_bundle(collected):
    """The types a ``*args`` parameter contributes, however they arrived.

    Typing folds a bundle into one ``StarArg`` tuple while a call site supplies
    its elements individually.  Only the folded form carries the ``StarArg``
    marker, so a genuine trailing tuple argument is never mistaken for a
    bundle the way a plain ``BaseTuple`` check would mistake it.
    """
    spread = []
    for arg_type in collected:
        if isinstance(arg_type, (types.StarArgTuple, types.StarArgUniTuple)):
            spread.extend(arg_type.types)
        else:
            spread.append(arg_type)
    return spread


_STAR_BUNDLES = (
    types.StarArgTuple,
    types.StarArgUniTuple,
    types.StarKwargTuple,
    types.StarKwargUniTuple,
)


def strip_star_args(numba_type):
    """The same tuple type without any ``*args`` or ``**kwargs`` bundle marker.

    ``StarArgTuple``/``StarArgUniTuple`` (and their ``**kwargs`` counterparts
    ``StarKwargTuple``/``StarKwargUniTuple``) record that a call site folded
    these types into one parameter.  That is true of the parameter and false of a
    value: an implementation returning ``args`` hands back an ordinary tuple,
    and the marker riding along makes whoever receives it mistake it for a
    bundle of their own and splice its elements in.  Strip it wherever a
    bundle becomes a value, so only a freshly folded parameter carries it.

    Recurse into nested tuples too: indexing a returned tuple can expose an
    inner bundle as an argument to another call.
    """
    if not isinstance(numba_type, types.BaseTuple):
        return numba_type
    element_types = tuple(strip_star_args(t) for t in numba_type.types)
    if element_types == numba_type.types and not isinstance(numba_type, _STAR_BUNDLES):
        return numba_type
    return types.BaseTuple.from_types(
        element_types, pyclass=getattr(numba_type, "instance_class", None)
    )


def canonical_call_key(impl_func, arg_types, kw_types):
    """Argument types laid out in the order *impl_func* declares its parameters.

    Binding puts every supplied type in the slot the callee declared for it, so
    the result does not depend on how the call spelled them: keywords in any
    order, an omitted default, and a ``*args`` bundle whether it arrives
    collected or spread all produce the same tuple.  Omitted defaults become
    ``types.Omitted`` and a bundle is spread inline, which is the form a call
    site supplies them in.

    Returns ``None`` when the arguments do not fit the declared parameters -- a
    caller comparing against a cache entry should read that as "not this one"
    rather than an error, since a mismatched arity is exactly what it is looking
    to rule out.
    """
    try:
        pysig = utils.pysignature(impl_func)
        ba = pysig.bind(*arg_types, **kw_types)
    except (TypeError, ValueError):
        return None

    key = []
    for name, param in pysig.parameters.items():
        if param.kind is param.VAR_KEYWORD:
            # The names go in alongside the types: the bundle's fields are
            # named, so keywords with the same types under other names are
            # another bundle, and so another entry.
            collected = ba.arguments.get(name, {})
            key.append(tuple(collected))
            key.extend(collected.values())
        elif name not in ba.arguments:
            # Unsupplied, so the callee will use its default.  Recording the
            # default itself keeps two calls that differ in what they omitted
            # from collapsing onto one key.
            key.append(types.Omitted(param.default))
        elif param.kind is param.VAR_POSITIONAL:
            key.extend(_spread_bundle(ba.arguments[name]))
        else:
            key.append(ba.arguments[name])
    return tuple(key)


def _select_overload_dispatcher(templates, entry_matches, cur_flags):
    """Pick the cached overload Dispatcher for *cur_flags* from *templates*.

    Scans every ``_impl_cache`` entry that *entry_matches* accepts, which is
    called as ``entry_matches(py_func, args, kws)`` with the entry's own
    implementation function and the positional and keyword types it was cached
    under: exact flag match first, then flags agreeing on every option the body
    read, then the first argument match.
    """
    observed = fallback = None
    for temp_cls in templates:
        if not hasattr(temp_cls, "_impl_cache"):
            continue
        result_cache = getattr(temp_cls, "_overload_result_cache", {})
        overload_func = getattr(temp_cls, "_overload_func", None)
        for cache_key, cache_value in temp_cls._impl_cache.items():
            if cache_value is None or len(cache_key) != 4:
                continue
            _, args, kws, entry_flags = cache_key
            args = tuple(args)
            disp, _ = cache_value
            if not hasattr(disp, "py_func"):
                continue
            if not entry_matches(disp.py_func, args, dict(kws)):
                continue
            if cur_flags is None or entry_flags == cur_flags:
                return disp
            # An entry resolved with no flags on the stack is only ever a fallback.
            if observed is None and entry_flags is not None:
                for reads in tuple(result_cache.get((overload_func, args, kws), ())):
                    if (
                        reads
                        and _flags_match_reads(entry_flags, reads)
                        and _flags_match_reads(cur_flags, reads)
                    ):
                        observed = disp
                        break
            if fallback is None:
                fallback = disp
    return observed if observed is not None else fallback


class _OverloadFunctionTemplate(AbstractTemplate):
    """
    A base class of templates for overload functions.
    """

    def _validate_sigs(self, typing_func, impl_func):
        # check that the impl func and the typing func have the same signature!
        typing_sig = utils.pysignature(typing_func)
        impl_sig = utils.pysignature(impl_func)
        # the typing signature is considered golden and must be adhered to by
        # the implementation...
        # Things that are valid:
        # 1. args match exactly
        # 2. kwargs match exactly in name and default value
        # 3. Use of *args in the same location by the same name in both typing
        #    and implementation signature
        # 4. Use of *args in the implementation signature to consume any number
        #    of arguments in the typing signature.
        # Things that are invalid:
        # 5. Use of *args in the typing signature that is not replicated
        #    in the implementing signature
        # 6. Use of **kwargs in only one of the typing and implementation
        #    signatures

        def get_args_kwargs(sig):
            kws = []
            args = []
            pos_arg = None
            kw_arg = None
            for x in sig.parameters.values():
                if x.kind == utils.pyParameter.VAR_KEYWORD:
                    kw_arg = x
                elif x.default == utils.pyParameter.empty:
                    args.append(x)
                    if x.kind == utils.pyParameter.VAR_POSITIONAL:
                        pos_arg = x
                else:
                    kws.append(x)
            return args, kws, pos_arg, kw_arg

        ty_args, ty_kws, ty_pos, ty_kw = get_args_kwargs(typing_sig)
        im_args, im_kws, im_pos, im_kw = get_args_kwargs(impl_sig)

        sig_fmt = "Typing signature:         %s\nImplementation signature: %s"
        sig_str = sig_fmt % (typing_sig, impl_sig)

        err_prefix = "Typing and implementation arguments differ in "

        if (ty_kw is None) != (im_kw is None) or (ty_kw and ty_kw.name != im_kw.name):
            # case 6. described above
            offending = ty_kw if im_kw is None else im_kw
            msg = (
                "The use of VAR_KEYWORD (e.g. **kwargs) is unsupported unless "
                "it appears by the same name in both the typing and the "
                "implementing function signature. (offending argument name is "
                "'%s')\n%s"
            ) % (offending, sig_str)
            raise InternalError(msg)

        a = ty_args
        b = im_args
        if ty_pos:
            if not im_pos:
                # case 5. described above
                msg = (
                    "VAR_POSITIONAL (e.g. *args) argument kind (offending "
                    "argument name is '%s') found in the typing function "
                    "signature, but is not in the implementing function "
                    "signature.\n%s"
                ) % (ty_pos, sig_str)
                raise InternalError(msg)
        else:
            if im_pos:
                # no *args in typing but there's a *args in the implementation
                # this is case 4. described above
                b = im_args[: im_args.index(im_pos)]
                try:
                    a = ty_args[: ty_args.index(b[-1]) + 1]
                except ValueError:
                    # there's no b[-1] arg name in the ty_args, something is
                    # very wrong, we can't work out a diff (*args consumes
                    # unknown quantity of args) so just report first error
                    specialized = "argument names.\n%s\nFirst difference: '%s'"
                    msg = err_prefix + specialized % (sig_str, b[-1])
                    raise InternalError(msg)

        def gen_diff(typing, implementing):
            diff = set(typing) ^ set(implementing)
            return "Difference: %s" % diff

        if a != b:
            specialized = "argument names.\n%s\n%s" % (sig_str, gen_diff(a, b))
            raise InternalError(err_prefix + specialized)

        # ensure kwargs are the same
        ty = [x.name for x in ty_kws]
        im = [x.name for x in im_kws]
        if ty != im:
            specialized = "keyword argument names.\n%s\n%s"
            msg = err_prefix + specialized % (sig_str, gen_diff(ty_kws, im_kws))
            raise InternalError(msg)
        same = [x.default for x in ty_kws] == [x.default for x in im_kws]
        if not same:
            specialized = "keyword argument default values.\n%s\n%s"
            msg = err_prefix + specialized % (sig_str, gen_diff(ty_kws, im_kws))
            raise InternalError(msg)

    def generic(self, args, kws):
        """
        Type the overloaded function by compiling the appropriate
        implementation for the given args.
        """
        from numba_cuda_mlir.numba_cuda.core.typed_passes import PreLowerStripPhis

        disp, new_args = self._get_impl(args, kws)
        if disp is None:
            return
        # Compile and type it for the given types
        disp_type = types.Dispatcher(disp)
        # Store the compiled overload for use in the lowering phase if there's
        # no inlining required (else functions are being compiled which will
        # never be used as they are inlined)
        if not self._inline.is_never_inline:
            # need to run the compiler front end up to type inference to compute
            # a signature
            from numba_cuda_mlir.numba_cuda.flags import Flags
            from numba_cuda_mlir.numba_cuda.core.inline_closurecall import InlineWorker
            from numba_cuda_mlir.lowering_utilities import context as mlir_context

            fcomp = disp._compiler
            flags = Flags()

            # Updating these causes problems?!
            # fcomp.targetdescr.options.parse_as_flags(flags,
            #                                         fcomp.targetoptions)
            # flags = fcomp._customize_flags(flags)

            # spoof a compiler pipline like the one that will be in use
            tyctx = fcomp.targetdescr.typing_context
            tgctx = fcomp.targetdescr.target_context
            targetoptions = mlir_context.get_compilation_options()

            compiler_inst = fcomp.pipeline_class(
                tyctx,
                tgctx,
                None,
                None,
                None,
                flags,
                None,
            )
            inlinee_transform = compiler_inst.state.metadata["inlinee_transform"]
            inline_worker = InlineWorker(
                tyctx,
                tgctx,
                fcomp.locals,
                compiler_inst,
                flags,
                None,
                targetoptions=targetoptions,
                inlinee_transform=inlinee_transform,
            )

            # If the inlinee contains something to trigger literal arg dispatch
            # then the pipeline call will unconditionally fail due to a raised
            # ForceLiteralArg exception. Therefore `resolve` is run first, as
            # type resolution must occur at some point, this will hit any
            # `literally` calls and because it's going via the dispatcher will
            # handle them correctly i.e. ForceLiteralArg propagates. This having
            # the desired effect of ensuring the pipeline call is only made in
            # situations that will succeed. For context see #5887.
            resolve = disp_type.dispatcher.get_call_template
            template, pysig, folded_args, kws = resolve(new_args, kws)
            function = inline_worker.transform_inlinee(disp_type.dispatcher.py_func, folded_args)
            ir, (typemap, return_type, calltypes, _) = inline_worker.type_callee(
                function, folded_args
            )
            ir = PreLowerStripPhis()._strip_phi_nodes(ir)
            ir._definitions = numba_cuda.core.ir_utils.build_definitions(ir.blocks)

            sig = Signature(return_type, folded_args, None)
            # this stores a load of info for the cost model function if supplied
            # it by default is None
            self._inline_overloads[sig.args] = {"folded_args": folded_args}
            # this stores the compiled overloads, if there's no compiled
            # overload available i.e. function is always inlined, the key still
            # needs to exist for type resolution

            # NOTE: If lowering is failing on a `_EmptyImplementationEntry`,
            #       the inliner has failed to inline this entry correctly.
            impl_init = _EmptyImplementationEntry("always inlined")
            self._compiled_overloads[sig.args] = impl_init
            if not self._inline.is_always_inline:
                # this branch is here because a user has supplied a function to
                # determine whether to inline or not. As a result both compiled
                # function and inliner info needed, delaying the computation of
                # this leads to an internal state mess at present. TODO: Fix!
                sig = disp_type.get_call_type(self.context, new_args, kws)
                self._compiled_overloads[sig.args] = disp_type.get_overload(sig)
                # store the inliner information, it's used later in the cost
                # model function call
            iinfo = _inline_info(ir, typemap, calltypes, sig)
            self._inline_overloads[sig.args] = {
                "folded_args": folded_args,
                "iinfo": iinfo,
            }
            # Store a copy of the kernel's info, as a device function compiled during
            # typing can overwrite it.
            inlined = mlir_context._inlined_overloads.get()
            if inlined is not None:
                inlined[self._overload_func, sig.args] = iinfo
        else:
            sig = disp_type.get_call_type(self.context, new_args, kws)
            if sig is None:  # can't resolve for this target
                return None
            self._compiled_overloads[sig.args] = disp_type.get_overload(sig)
        # Keyed on sig.args, which the return type does not take part in, so
        # the registrations above stay addressable by the same key.
        return_type = strip_star_args(sig.return_type)
        return sig if return_type == sig.return_type else sig.replace(return_type=return_type)

    def _get_impl(self, args, kws):
        """Get implementation given the argument types.

        Returning a Dispatcher object.  The Dispatcher object is cached
        internally in `self._impl_cache`.
        """
        flags = targetconfig.ConfigStack.top_or_none()
        cache_key = self.context, tuple(args), tuple(kws.items()), flags
        try:
            impl, args = self._impl_cache[cache_key]
            return impl, args
        except KeyError:
            # pass and try outside the scope so as to not have KeyError with a
            # nested addition error in the case the _build_impl fails
            pass
        impl, args = self._build_impl(cache_key, args, kws)
        return impl, args

    def _get_jit_decorator(self):
        """Gets a jit decorator suitable for the current target"""
        from numba_cuda_mlir.descriptor import mlir_jit

        return mlir_jit

    def _call_overload_func(self, args, kws):
        """Run the overload body, memoized on the option values it was observed to read.

        Each entry records the ``(option, repr)`` pairs its run read; a lookup reuses
        the first entry the active flags agree with.  Without flags on the stack
        nothing can be observed, so nothing is cached.
        """
        flags = targetconfig.ConfigStack.top_or_none()
        if flags is None:
            return self._overload_func(*args, **kws)

        base = self._overload_func, tuple(args), tuple(kws.items())
        entries = self._overload_result_cache.setdefault(base, {})
        for reads, result in tuple(entries.items()):
            if _flags_match_reads(flags, reads):
                return result

        result, names = _run_recording_flag_reads(self._overload_func, args, kws)
        entries[_record_flag_reads(flags, names)] = result
        return result

    def _build_impl(self, cache_key, args, kws):
        """Build and cache the implementation.

        Given the positional (`args`) and keyword arguments (`kws`), obtains
        the `overload` implementation and wrap it in a Dispatcher object.
        The expected argument types are returned for use by type-inference.
        The expected argument types are only different from the given argument
        types if there is an imprecise type in the given argument types.

        Parameters
        ----------
        cache_key : hashable
            The key used for caching the implementation.
        args : Tuple[Type]
            Types of positional argument.
        kws : Dict[Type]
            Types of keyword argument.

        Returns
        -------
        disp, args :
            On success, returns `(Dispatcher, Tuple[Type])`.
            On failure, returns `(None, None)`.

        """
        jitter = self._get_jit_decorator()

        # Get the overload implementation for the given types
        ov_sig = inspect.signature(self._overload_func)
        try:
            ov_sig.bind(*args, **kws)
        except TypeError as e:
            # bind failed, raise, if there's a
            # ValueError then there's likely unrecoverable
            # problems
            raise TypingError(str(e)) from e
        else:
            ovf_result = self._call_overload_func(args, kws)

        if ovf_result is None:
            # No implementation => fail typing
            self._impl_cache[cache_key] = None, None
            return None, None
        elif isinstance(ovf_result, tuple):
            # The implementation returned a signature that the type-inferencer
            # should be using.
            sig, pyfunc = ovf_result
            args = sig.args
            kws = {}
            cache_key = None  # don't cache
        else:
            # Regular case
            pyfunc = ovf_result

        # Check type of pyfunc
        if not isinstance(pyfunc, FunctionType):
            msg = "Implementation function returned by `@overload` has an unexpected type.  Got {}"
            raise AssertionError(msg.format(pyfunc))

        # check that the typing and impl sigs match up
        if self._strict:
            self._validate_sigs(self._overload_func, pyfunc)
        # Make dispatcher
        jitdecor = jitter(**self._jit_options)
        disp = jitdecor(pyfunc)
        typing_registry = getattr(type(self), "_typing_registry", None)
        if typing_registry is not None:
            disp.targetdescr.typing_context.install_registry(typing_registry)
        # Make sure that the implementation can be fully compiled
        disp_type = types.Dispatcher(disp)
        disp_type.get_call_type(self.context, args, kws)
        if cache_key is not None:
            self._impl_cache[cache_key] = disp, args
        return disp, args

    def get_impl_key(self, sig):
        """
        Return the key for looking up the implementation for the given
        signature on the target context.
        """
        return self._compiled_overloads[sig.args]

    @classmethod
    def get_source_info(cls):
        """Return a dictionary with information about the source code of the
        implementation.

        Returns
        -------
        info : dict
            - "kind" : str
                The implementation kind.
            - "name" : str
                The name of the function that provided the definition.
            - "sig" : str
                The formatted signature of the function.
            - "filename" : str
                The name of the source file.
            - "lines": tuple (int, int)
                First and list line number.
            - "docstring": str
                The docstring of the definition.
        """
        basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))
        impl = cls._overload_func
        code, firstlineno, path = cls.get_source_code_info(impl)
        sig = str(utils.pysignature(impl))
        info = {
            "kind": "overload",
            "name": getattr(impl, "__qualname__", impl.__name__),
            "sig": sig,
            "filename": utils.safe_relpath(path, start=basepath),
            "lines": (firstlineno, firstlineno + len(code) - 1),
            "docstring": impl.__doc__,
        }
        return info

    def get_template_info(self):
        basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))
        impl = self._overload_func
        code, firstlineno, path = self.get_source_code_info(impl)
        sig = str(utils.pysignature(impl))
        info = {
            "kind": "overload",
            "name": getattr(impl, "__qualname__", impl.__name__),
            "sig": sig,
            "filename": utils.safe_relpath(path, start=basepath),
            "lines": (firstlineno, firstlineno + len(code) - 1),
            "docstring": impl.__doc__,
        }
        return info


def make_overload_template(
    func,
    overload_func,
    jit_options,
    strict,
    inline,
    prefer_literal=False,
    base=_OverloadFunctionTemplate,
    **kwargs,
):
    """
    Make a template class for function *func* overloaded by *overload_func*.
    Compiler options are passed as a dictionary to *jit_options*.
    """
    func_name = getattr(func, "__name__", str(func))
    name = "OverloadTemplate_%s" % (func_name,)
    dct = dict(
        key=func,
        _overload_func=staticmethod(overload_func),
        _impl_cache={},
        _overload_result_cache={},
        _compiled_overloads={},
        _jit_options=jit_options,
        _strict=strict,
        _inline=staticmethod(InlineOptions(inline)),
        _inline_overloads={},
        prefer_literal=prefer_literal,
        metadata=kwargs,
    )
    return type(base)(name, (base,), dct)


class _TargetRegistryProxy:
    def __init__(self, registry, target_context):
        self._registry = registry
        self._target_context = target_context

    def _wrap_decorator(self, decorator):
        def install_after_registration(impl):
            result = decorator(impl)
            self._target_context.install_registry(self._registry)
            return result

        return install_after_registration

    def lower(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower(*args, **kwargs))

    def lower_getattr(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_getattr(*args, **kwargs))

    def lower_getattr_generic(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_getattr_generic(*args, **kwargs))

    def lower_setattr(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_setattr(*args, **kwargs))

    def lower_setattr_generic(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_setattr_generic(*args, **kwargs))

    def lower_cast(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_cast(*args, **kwargs))

    def lower_constant(self, *args, **kwargs):
        return self._wrap_decorator(self._registry.lower_constant(*args, **kwargs))


class _TemplateTargetHelperMixin:
    """Mixin for helper methods that assist with target/registry resolution"""

    _cached_target_registry_proxy = None

    def _get_target_registry(self, reason):
        """Returns the registry for the current target.

        Parameters
        ----------
        reason: str
            Reason for the resolution. Expects a noun.
        Returns
        -------
        reg : a registry suitable for the current target.
        """
        cached = _TemplateTargetHelperMixin._cached_target_registry_proxy
        if cached is not None:
            return cached

        from numba_cuda_mlir.numba_cuda.descriptor import cuda_target

        cuda_target.ensure_initialized()
        tgtctx = cuda_target.target_context

        # ---------------------------------------------------------------------
        # XXX: In upstream Numba, this function would prefer the builtin
        # registry if it was installed in the target (as it is for the CUDA
        # target). The builtin registry has been removed from this file (it was
        # initialized as `builtin_registry = Registry()`) as it would duplicate
        # the builtin registry in upstream Numba, which would be likely to lead
        # to confusion / mixing things up between two builtin registries. The
        # comment that accompanied this behaviour is left here, even though the
        # code that would pick the builtin registry has been removed, for the
        # benefit of future understanding.
        #
        # ---------------------------------------------------------------------
        #
        # Comment left in from upstream:
        #
        # This is all workarounds...
        # The issue is that whilst targets shouldn't care about which registry
        # in which to register lowering implementations, the CUDA target
        # "borrows" implementations from the CPU from specific registries. This
        # means that if some impl is defined via @intrinsic, e.g. numba.*unsafe
        # modules, _AND_ CUDA also makes use of the same impl, then it's
        # required that the registry in use is one that CUDA borrows from. This
        # leads to the following expression where by the CPU builtin_registry is
        # used if it is in the target context as a known registry (i.e. the
        # target installed it) and if it is not then it is assumed that the
        # registries for the target are unbound to any other target and so it's
        # fine to use any of them as a place to put lowering impls.
        #
        # NOTE: This will need subsequently fixing again when targets use solely
        # the extension APIs to describe their implementation. The issue will be
        # that the builtin_registry should contain _just_ the stack allocated
        # implementations and low level target invariant things and should not
        # be modified further. It should be acceptable to remove the `then`
        # branch and just keep the `else`.
        # =====================================================================

        # Pick a registry in which to install intrinsics
        with tgtctx._registry_lock:
            reg = next(iter(tgtctx._registries))
        proxy = _TargetRegistryProxy(reg, tgtctx)
        _TemplateTargetHelperMixin._cached_target_registry_proxy = proxy
        return proxy


class _IntrinsicTemplate(_TemplateTargetHelperMixin, AbstractTemplate):
    """
    A base class of templates for intrinsic definition
    """

    def generic(self, args, kws):
        """
        Type the intrinsic by the arguments.
        """
        lower_builtin = self._get_target_registry("intrinsic").lower
        cache_key = self.context, args, tuple(kws.items())
        try:
            return self._impl_cache[cache_key]
        except KeyError:
            pass
        result = self._definition_func(self.context, *args, **kws)
        if result is None:
            return
        [sig, imp] = result
        self.context.check_intrinsic_codegen(self.key, sig, imp)
        pysig = utils.pysignature(self._definition_func)
        # omit context argument from user function
        parameters = list(pysig.parameters.values())[1:]
        sig = sig.replace(pysig=pysig.replace(parameters=parameters))
        self._impl_cache[cache_key] = sig
        self._overload_cache[sig.args] = imp
        # register the lowering
        lower_builtin(imp, *sig.args)(imp)
        return sig

    def get_impl_key(self, sig):
        """
        Return the key for looking up the implementation for the given
        signature on the target context.
        """
        return self._overload_cache[sig.args]

    def get_template_info(self):
        basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))
        impl = self._definition_func
        code, firstlineno, path = self.get_source_code_info(impl)
        sig = str(utils.pysignature(impl))
        info = {
            "kind": "intrinsic",
            "name": getattr(impl, "__qualname__", impl.__name__),
            "sig": sig,
            "filename": utils.safe_relpath(path, start=basepath),
            "lines": (firstlineno, firstlineno + len(code) - 1),
            "docstring": impl.__doc__,
        }
        return info


def make_intrinsic_template(handle, defn, name, *, prefer_literal=False, kwargs=None):
    """
    Make a template class for a intrinsic handle *handle* defined by the
    function *defn*.  The *name* is used for naming the new template class.
    """
    kwargs = MappingProxyType({} if kwargs is None else kwargs)
    base = _IntrinsicTemplate
    name = "_IntrinsicTemplate_%s" % (name)
    dct = dict(
        key=handle,
        _definition_func=staticmethod(defn),
        _impl_cache={},
        _overload_cache={},
        prefer_literal=prefer_literal,
        metadata=kwargs,
    )
    return type(base)(name, (base,), dct)


class AttributeTemplate:
    def __init__(self, context):
        self.context = context

    def resolve(self, value, attr):
        return self._resolve(value, attr)

    def _resolve(self, value, attr):
        fn = getattr(self, "resolve_%s" % attr, None)
        if fn is None:
            fn = self.generic_resolve
            if fn is NotImplemented:
                if isinstance(value, types.Module):
                    return self.context.resolve_module_constants(value, attr)
                else:
                    return None
            else:
                return fn(value, attr)
        else:
            return fn(value)

    generic_resolve = NotImplemented


class _OverloadAttributeTemplate(_TemplateTargetHelperMixin, AttributeTemplate):
    """
    A base class of templates for @overload_attribute functions.
    """

    is_method = False

    def __init__(self, context):
        super().__init__(context)
        self.context = context
        self._init_once()

    def _init_once(self):
        cls = type(self)
        attr = cls._attr

        lower_getattr = self._get_target_registry("attribute").lower_getattr

        @lower_getattr(cls.key, attr)
        def getattr_impl(context, builder, typ, value):
            typingctx = context.typing_context
            fnty = cls._get_function_type(typingctx, typ)
            sig = cls._get_signature(typingctx, fnty, (typ,), {})
            call = context.get_function(fnty, sig)
            return call(builder, (value,))

    def _resolve(self, typ, attr):
        if self._attr != attr:
            return None
        fnty = self._get_function_type(self.context, typ)
        sig = self._get_signature(self.context, fnty, (typ,), {})
        # There should only be one template
        for template in fnty.templates:
            self._inline_overloads.update(template._inline_overloads)
        return sig.return_type

    @classmethod
    def _get_signature(cls, typingctx, fnty, args, kws):
        sig = fnty.get_call_type(typingctx, args, kws)
        sig = sig.replace(pysig=utils.pysignature(cls._overload_func))
        return sig

    @classmethod
    def _get_function_type(cls, typingctx, typ):
        return typingctx.resolve_value_type(cls._overload_func)


class _OverloadMethodTemplate(_OverloadAttributeTemplate):
    """
    A base class of templates for @overload_method functions.
    """

    is_method = True

    def _init_once(self):
        """
        Overriding parent definition
        """
        attr = self._attr

        registry = self._get_target_registry("method")

        @registry.lower((self.key, attr), self.key, types.VarArg(types.Any))
        def method_impl(context, builder, sig, args):
            typ = sig.args[0]
            typing_context = context.typing_context
            fnty = self._get_function_type(typing_context, typ)
            sig = self._get_signature(typing_context, fnty, sig.args, {})
            call = context.get_function(fnty, sig)
            # Link dependent library
            context.add_linking_libs(getattr(call, "libs", ()))
            return call(builder, args)

    def _resolve(self, typ, attr):
        if self._attr != attr:
            return None

        if isinstance(typ, types.TypeRef):
            assert typ == self.key
        elif isinstance(typ, types.Callable):
            assert typ == self.key
        else:
            assert isinstance(typ, self.key)

        class MethodTemplate(AbstractTemplate):
            key = (self.key, attr)
            _inline = self._inline
            _overload_func = staticmethod(self._overload_func)
            _inline_overloads = self._inline_overloads
            prefer_literal = self.prefer_literal

            def generic(_, args, kws):
                args = (typ,) + tuple(args)
                fnty = self._get_function_type(self.context, typ)
                sig = self._get_signature(self.context, fnty, args, kws)
                sig = sig.replace(pysig=utils.pysignature(self._overload_func))
                for template in fnty.templates:
                    self._inline_overloads.update(template._inline_overloads)
                if sig is not None:
                    return sig.as_method()

            def get_template_info(self):
                basepath = os.path.dirname(os.path.dirname(os.path.dirname(numba_cuda.__file__)))
                impl = self._overload_func
                code, firstlineno, path = self.get_source_code_info(impl)
                sig = str(utils.pysignature(impl))
                info = {
                    "kind": "overload_method",
                    "name": getattr(impl, "__qualname__", impl.__name__),
                    "sig": sig,
                    "filename": utils.safe_relpath(path, start=basepath),
                    "lines": (firstlineno, firstlineno + len(code) - 1),
                    "docstring": impl.__doc__,
                }

                return info

        return types.BoundFunction(MethodTemplate, typ)


def make_overload_attribute_template(
    typ,
    attr,
    overload_func,
    inline="never",
    prefer_literal=False,
    base=_OverloadAttributeTemplate,
    **kwargs,
):
    """
    Make a template class for attribute *attr* of *typ* overloaded by
    *overload_func*.
    """
    assert isinstance(typ, types.Type) or issubclass(typ, types.Type)
    name = "OverloadAttributeTemplate_%s_%s" % (typ, attr)
    # Note the implementation cache is subclass-specific
    dct = dict(
        key=typ,
        _attr=attr,
        _impl_cache={},
        _inline=staticmethod(InlineOptions(inline)),
        _inline_overloads={},
        _overload_func=staticmethod(overload_func),
        prefer_literal=prefer_literal,
        metadata=kwargs,
    )
    obj = type(base)(name, (base,), dct)
    return obj


def make_overload_method_template(typ, attr, overload_func, inline, prefer_literal=False, **kwargs):
    """
    Make a template class for method *attr* of *typ* overloaded by
    *overload_func*.
    """
    return make_overload_attribute_template(
        typ,
        attr,
        overload_func,
        inline=inline,
        base=_OverloadMethodTemplate,
        prefer_literal=prefer_literal,
        **kwargs,
    )


def bound_function(template_key):
    """
    Wrap an AttributeTemplate resolve_* method to allow it to
    resolve an instance method's signature rather than a instance attribute.
    The wrapped method must return the resolved method's signature
    according to the given self type, args, and keywords.

    It is used thusly:

        class ComplexAttributes(AttributeTemplate):
            @bound_function("complex.conjugate")
            def resolve_conjugate(self, ty, args, kwds):
                return ty

    *template_key* (e.g. "complex.conjugate" above) will be used by the
    target to look up the method's implementation, as a regular function.
    """

    def wrapper(method_resolver):
        @functools.wraps(method_resolver)
        def attribute_resolver(self, ty):
            class MethodTemplate(AbstractTemplate):
                key = template_key

                def generic(_, args, kws):
                    sig = method_resolver(self, ty, args, kws)
                    if sig is not None and sig.recvr is None:
                        sig = sig.replace(recvr=ty)
                    return sig

            return types.BoundFunction(MethodTemplate, ty)

        return attribute_resolver

    return wrapper


# -----------------------------


class Registry:
    """
    A registry of typing declarations.  The registry stores such declarations
    for functions, attributes and globals.
    """

    def __init__(self):
        self.functions = []
        self.attributes = []
        self.globals = []
        self._version = 0
        self._lock = threading.RLock()

    def _append(self, name, item):
        with self._lock:
            getattr(self, name).append(item)
            self._version += 1

    def register(self, item):
        self._append("functions", item)
        return item

    def register_attr(self, item):
        self._append("attributes", item)
        return item

    def register_global(self, val=None, typ=None, **kwargs):
        """
        Register the typing of a global value.
        Functional usage with a Numba type::
            register_global(value, typ)

        Decorator usage with a template class::
            @register_global(value, typing_key=None)
            class Template: ...
        """
        if typ is not None:
            # register_global(val, typ)
            assert val is not None
            assert not kwargs
            self._append("globals", (val, typ))
        else:

            def decorate(cls, typing_key):
                class Template(cls):
                    key = typing_key

                if callable(val):
                    typ = types.Function(Template)
                else:
                    raise TypeError("cannot infer type for global value %r")
                self._append("globals", (val, typ))
                return cls

            # register_global(val, typing_key=None)(<template class>)
            assert val is not None
            typing_key = kwargs.pop("typing_key", val)
            assert not kwargs
            if typing_key is val:
                # Check the value is globally reachable, as it is going
                # to be used as the key.
                mod = sys.modules[val.__module__]
                if getattr(mod, val.__name__) is not val:
                    raise ValueError(
                        "%r is not globally reachable as '%s.%s'"
                        % (mod, val.__module__, val.__name__)
                    )

            def decorator(cls):
                return decorate(cls, typing_key)

            return decorator


class BaseRegistryLoader:
    """
    An incremental loader for a registry.  Each new call to
    new_registrations() will iterate over the not yet seen registrations.

    The reason for this object is multiple:
    - there can be several contexts
    - each context wants to install all registrations
    - registrations can be added after the first installation, so contexts
      must be able to get the "new" installations

    Therefore each context maintains its own loaders for each existing
    registry, without duplicating the registries themselves.
    """

    def __init__(self, registry):
        self._registry = registry
        self._positions = dict.fromkeys(self.registry_items, 0)

    def new_registrations(self, name):
        def snapshot():
            registrations = getattr(self._registry, name)
            start = self._positions[name]
            stop = len(registrations)
            return registrations[start:stop], stop

        lock = getattr(self._registry, "_lock", None)
        if lock is None:
            items, stop = snapshot()
        else:
            with lock:
                items, stop = snapshot()
        for item in items:
            yield item
        self._positions[name] = stop


class RegistryLoader(BaseRegistryLoader):
    """
    An incremental loader for a typing registry.
    """

    registry_items = ("functions", "attributes", "globals")


builtin_registry = Registry()
infer = builtin_registry.register
infer_getattr = builtin_registry.register_attr
infer_global = builtin_registry.register_global
