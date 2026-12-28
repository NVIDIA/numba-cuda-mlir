# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause

import ctypes
import gc
import sys
import unittest

import numpy as np

from numba_cuda_mlir.numba_cuda.cudadrv import driver
from numba_cuda_mlir.numba_cuda.cudadrv import devices
from numba_cuda_mlir.testing import NumbaCUDATestCase


class TestCudaMemory(NumbaCUDATestCase):
    def setUp(self):
        super().setUp()
        self.context = devices.get_context()

    def tearDown(self):
        self.context.reset()
        del self.context
        super().tearDown()

    def _template(self, obj):
        self.assertTrue(driver.is_device_memory(obj))
        driver.require_device_memory(obj)
        expected_class = ctypes.c_size_t
        self.assertTrue(isinstance(obj.device_ctypes_pointer, expected_class))

    def test_device_memory(self):
        devmem = self.context.memalloc(1024)
        self._template(devmem)

    def test_device_view(self):
        devmem = self.context.memalloc(1024)
        self._template(devmem.view(10))

    def test_host_alloc(self):
        devmem = self.context.memhostalloc(1024, mapped=True)
        self._template(devmem)

    def test_pinned_memory(self):
        ary = np.arange(10)
        devmem = self.context.mempin(
            ary, ary.ctypes.data, ary.size * ary.dtype.itemsize, mapped=True
        )
        self._template(devmem)

    def test_managed_memory(self):
        devmem = self.context.memallocmanaged(1024)
        self._template(devmem)

    def test_derived_pointer(self):
        # Use MemoryPointer.view to create derived pointer

        def handle_val(mem):
            return int(mem.handle)

        def check(m, offset):
            # create view
            v1 = m.view(offset)
            self.assertEqual(handle_val(v1.owner), handle_val(m))
            self.assertEqual(m.refct, 2)
            self.assertEqual(handle_val(v1) - offset, handle_val(v1.owner))
            # create a view
            v2 = v1.view(offset)
            self.assertEqual(handle_val(v2.owner), handle_val(m))
            self.assertEqual(handle_val(v2) - offset * 2, handle_val(v2.owner))
            self.assertEqual(m.refct, 3)
            del v2
            self.assertEqual(m.refct, 2)
            del v1
            self.assertEqual(m.refct, 1)

        m = self.context.memalloc(1024)
        check(m=m, offset=0)
        check(m=m, offset=1)

    def test_user_extension(self):
        # User can use MemoryPointer to wrap externally defined pointers.
        # This test checks if the finalizer is invoked at correct time
        fake_ptr = ctypes.c_void_p(0xDEADBEEF)
        dtor_invoked = [0]

        def dtor():
            dtor_invoked[0] += 1

        # Ensure finalizer is called when pointer is deleted
        ptr = driver.MemoryPointer(context=self.context, pointer=fake_ptr, size=40, finalizer=dtor)
        self.assertEqual(dtor_invoked[0], 0)
        del ptr
        self.assertEqual(dtor_invoked[0], 1)

        # Ensure removing derived pointer doesn't call finalizer
        ptr = driver.MemoryPointer(context=self.context, pointer=fake_ptr, size=40, finalizer=dtor)
        owned = ptr.own()
        del owned
        self.assertEqual(dtor_invoked[0], 1)
        del ptr
        self.assertEqual(dtor_invoked[0], 2)

    def test_owned_pointer_deref_after_cyclic_gc_finalization(self):
        fake_ptr = ctypes.c_void_p(0xDEADBEEF)
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: unraisable.append(args.exc_value)
        try:
            dtor_invoked = [0]
            mem = driver.AutoFreePointer(
                context=self.context,
                pointer=fake_ptr,
                size=40,
                finalizer=lambda: dtor_invoked.__setitem__(0, dtor_invoked[0] + 1),
            )
            view = mem.own().view(0)
            view._cycle = view
            del mem, view
            gc.collect()
            self.assertEqual(dtor_invoked[0], 1)
            self.assertEqual(unraisable, [])

            dtor_invoked = [0]
            mem = driver.AutoFreePointer(
                context=self.context,
                pointer=fake_ptr,
                size=40,
                finalizer=lambda: dtor_invoked.__setitem__(0, dtor_invoked[0] + 1),
            )
            owned = mem.own()
            mem._cycle = mem
            owned._cycle = owned
            del mem, owned
            gc.collect()
            self.assertEqual(dtor_invoked[0], 1)
            self.assertEqual(unraisable, [])
        finally:
            sys.unraisablehook = old_hook

    def test_owned_pointer_deref_after_explicit_free(self):
        fake_ptr = ctypes.c_void_p(0xDEADBEEF)
        dtor_invoked = [0]
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: unraisable.append(args.exc_value)
        try:
            mem = driver.AutoFreePointer(
                context=self.context,
                pointer=fake_ptr,
                size=40,
                finalizer=lambda: dtor_invoked.__setitem__(0, dtor_invoked[0] + 1),
            )
            owned = mem.own()
            view = owned.view(0)
            del mem
            owned.free()
            with self.assertRaisesRegex(RuntimeError, "Freeing dead memory"):
                owned.free()
            del owned, view
            gc.collect()
            self.assertEqual(dtor_invoked[0], 1)
            self.assertEqual(unraisable, [])
        finally:
            sys.unraisablehook = old_hook


class TestCudaMemoryFunctions(NumbaCUDATestCase):
    def setUp(self):
        super().setUp()
        self.context = devices.get_context()

    def tearDown(self):
        self.context.reset()
        del self.context
        super().tearDown()

    def test_memcpy(self):
        hstary = np.arange(100, dtype=np.uint32)
        hstary2 = np.arange(100, dtype=np.uint32)
        sz = hstary.size * hstary.dtype.itemsize
        devary = self.context.memalloc(sz)

        driver.host_to_device(devary, hstary, sz)
        driver.device_to_host(hstary2, devary, sz)

        self.assertTrue(np.all(hstary == hstary2))

    def test_memset(self):
        dtype = np.dtype("uint32")
        n = 10
        sz = dtype.itemsize * 10
        devary = self.context.memalloc(sz)
        driver.device_memset(devary, 0xAB, sz)

        hstary = np.empty(n, dtype=dtype)
        driver.device_to_host(hstary, devary, sz)

        hstary2 = np.array([0xABABABAB] * n, dtype=np.dtype("uint32"))
        self.assertTrue(np.all(hstary == hstary2))

    def test_d2d(self):
        hst = np.arange(100, dtype=np.uint32)
        hst2 = np.empty_like(hst)
        sz = hst.size * hst.dtype.itemsize
        dev1 = self.context.memalloc(sz)
        dev2 = self.context.memalloc(sz)
        driver.host_to_device(dev1, hst, sz)
        driver.device_to_device(dev2, dev1, sz)
        driver.device_to_host(hst2, dev2, sz)
        self.assertTrue(np.all(hst == hst2))


class TestMVExtent(NumbaCUDATestCase):
    def test_c_contiguous_array(self):
        ary = np.arange(100)
        arysz = ary.dtype.itemsize * ary.size
        s, _ = driver.host_memory_extents(ary)
        self.assertTrue(ary.ctypes.data == s)
        self.assertTrue(arysz == driver.host_memory_size(ary))

    def test_f_contiguous_array(self):
        ary = np.asfortranarray(np.arange(100).reshape(2, 50))
        arysz = ary.dtype.itemsize * np.prod(ary.shape)
        s, _ = driver.host_memory_extents(ary)
        self.assertTrue(ary.ctypes.data == s)
        self.assertTrue(arysz == driver.host_memory_size(ary))

    def test_single_element_array(self):
        ary = np.asarray(np.uint32(1234))
        arysz = ary.dtype.itemsize
        s, _ = driver.host_memory_extents(ary)
        self.assertTrue(ary.ctypes.data == s)
        self.assertTrue(arysz == driver.host_memory_size(ary))

    def test_ctypes_struct(self):
        class mystruct(ctypes.Structure):
            _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int)]

        data = mystruct(x=123, y=432)
        sz = driver.host_memory_size(data)
        self.assertTrue(ctypes.sizeof(data) == sz)

    def test_ctypes_double(self):
        data = ctypes.c_double(1.234)
        sz = driver.host_memory_size(data)
        self.assertTrue(ctypes.sizeof(data) == sz)


if __name__ == "__main__":
    unittest.main()
