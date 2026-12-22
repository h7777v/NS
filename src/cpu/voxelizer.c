#ifdef _DEBUG
#undef _DEBUG
#define NS_RESTORE_DEBUG
#endif

#include <Python.h>

#ifdef NS_RESTORE_DEBUG
#define _DEBUG
#undef NS_RESTORE_DEBUG
#endif

#include "voxelizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef NS_PYTHON_DIR
#error "NS_PYTHON_DIR is not defined"
#endif

#ifndef NS_VOXELIZER_BIN
#error "NS_VOXELIZER_BIN is not defined"
#endif

static int ns_owns_python = 0;

int ns_python_init(void){
    if(!Py_IsInitialized()){
        Py_Initialize();
        ns_owns_python = 1;
    }

    PyObject *sys_path = PySys_GetObject("path");
    if(!sys_path){
        fprintf(stderr, "Failed to get Python sys.path\n");
        return 0;
    }

    PyObject *python_dir = PyUnicode_FromString(NS_PYTHON_DIR);
    if(!python_dir){
        PyErr_Print();
        return 0;
    }

    int found = PySequence_Contains(sys_path, python_dir);
    int status = found == 0 ? PyList_Insert(sys_path, 0, python_dir) : found;

    Py_DECREF(python_dir);

    if(status < 0){
        PyErr_Print();
        return 0;
    }

    return 1;
}

int ns_load_mesh(const char *module_name, const char *path, double actual_length, int nx, int ny, int nz, double res, const char *front, double x0, int ground, NSVoxelResult *result){
    if(!result){
        return 0;
    }

    result->voxels = NULL;
    result->voxel_count = 0;
    result->watertight = 0;

    if(!Py_IsInitialized() || !module_name || !path || !front || nx <= 0 || ny <= 0 || nz <= 0){
        fprintf(stderr, "Invalid voxelizer arguments or Python is not initialized\n");
        return 0;
    }

    size_t voxel_count = (size_t)nx * (size_t)ny * (size_t)nz;
    if(voxel_count / (size_t)nx / (size_t)ny != (size_t)nz){
        fprintf(stderr, "Voxel count overflow\n");
        return 0;
    }

    PyObject *module = PyImport_ImportModule(module_name);
    if(!module){
        PyErr_Print();
        return 0;
    }

    PyObject *function = PyObject_GetAttrString(module, "load_mesh");
    Py_DECREF(module);

    if(!function){
        PyErr_Print();
        return 0;
    }

    if(!PyCallable_Check(function)){
        fprintf(stderr, "%s.load_mesh is not callable\n", module_name);
        Py_DECREF(function);
        return 0;
    }

    PyObject *output = PyObject_CallFunction(function, "sdsiiidsdO", path, actual_length, NS_VOXELIZER_BIN, nx, ny, nz, res, front, x0, ground ? Py_True : Py_False);
    Py_DECREF(function);

    if(!output){
        PyErr_Print();
        return 0;
    }

    if(!PyTuple_Check(output) || PyTuple_Size(output) != 2){
        fprintf(stderr, "load_mesh returned an invalid result: expected a 2-element tuple\n");
        Py_DECREF(output);
        return 0;
    }

    PyObject *voxels = PyTuple_GetItem(output, 0);
    PyObject *watertight = PyTuple_GetItem(output, 1);

    Py_buffer buffer;
    if(PyObject_GetBuffer(voxels, &buffer, PyBUF_CONTIG_RO) != 0){
        PyErr_Print();
        Py_DECREF(output);
        return 0;
    }

    if(buffer.len < 0 || (size_t)buffer.len != voxel_count || buffer.itemsize != 1){
        fprintf(stderr, "Voxel buffer has an invalid size or item type\n");
        PyBuffer_Release(&buffer);
        Py_DECREF(output);
        return 0;
    }

    uint8_t *data = malloc(voxel_count);
    if(!data){
        fprintf(stderr, "Failed to allocate voxel buffer\n");
        PyBuffer_Release(&buffer);
        Py_DECREF(output);
        return 0;
    }

    memcpy(data, buffer.buf, voxel_count);
    PyBuffer_Release(&buffer);

    int is_watertight = PyObject_IsTrue(watertight);
    if(is_watertight < 0){
        PyErr_Print();
        free(data);
        Py_DECREF(output);
        return 0;
    }

    result->voxels = data;
    result->voxel_count = voxel_count;
    result->watertight = is_watertight;

    Py_DECREF(output);
    return 1;
}

void ns_voxel_result_free(NSVoxelResult *result){
    if(!result){
        return;
    }

    free(result->voxels);

    result->voxels = NULL;
    result->voxel_count = 0;
    result->watertight = 0;
}

int ns_python_shutdown(void){
    if(!ns_owns_python){
        return 1;
    }

    ns_owns_python = 0;

    return Py_FinalizeEx() == 0;
}
