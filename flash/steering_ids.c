#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <string.h>

static PyObject *is_flat(PyObject *self, PyObject *ids) {
    if (!PyList_CheckExact(ids)) Py_RETURN_FALSE;
    Py_ssize_t n = PyList_GET_SIZE(ids);
    for (Py_ssize_t i = 0; i < n; ++i)
        if (!PyLong_CheckExact(PyList_GET_ITEM(ids, i))) Py_RETURN_FALSE;
    Py_RETURN_TRUE;
}

static PyObject *pack_ids(PyObject *self, PyObject *ids) {
    if (!PyList_CheckExact(ids)) Py_RETURN_NONE;
    Py_ssize_t n = PyList_GET_SIZE(ids);
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(int)) Py_RETURN_NONE;
    PyObject *buf = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    if (!buf) return NULL;
    char *ptr = PyBytes_AS_STRING(buf);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *v = PyList_GET_ITEM(ids, i);
        if (!PyLong_CheckExact(v)) goto fallback;
        int overflow = 0;
        long z = PyLong_AsLongAndOverflow(v, &overflow);
        if (overflow || z < INT_MIN || z > INT_MAX) goto fallback;
        int x = (int)z;
        memcpy(ptr + i * sizeof(int), &x, sizeof(int));
    }
    return buf;
fallback:
    Py_DECREF(buf);
    Py_RETURN_NONE;
}

static PyObject *pack_q(PyObject *self, PyObject *ids) {
    Py_buffer view;
    if (PyObject_GetBuffer(ids, &view, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0)
        return NULL;
    if (!view.format || strcmp(view.format, "q") != 0 || view.ndim != 1 ||
        view.itemsize != sizeof(long long) || view.len % sizeof(long long) ||
        !PyBuffer_IsContiguous(&view, 'C')) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    Py_ssize_t n = view.len / (Py_ssize_t)sizeof(long long);
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    if (out) {
        char *buf = PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < n; ++i) {
            long long v;
            memcpy(&v, (const char *)view.buf + i * sizeof(v), sizeof(v));
            if (v < INT_MIN || v > INT_MAX) {
                PyBuffer_Release(&view);
                Py_DECREF(out);
                Py_RETURN_NONE;
            }
            int x = (int)v;
            memcpy(buf + i * sizeof(x), &x, sizeof(x));
        }
    }
    PyBuffer_Release(&view);
    return out;
}

static PyObject *transfer_q(PyObject *self, PyObject *args) {
    PyObject *ids, *arr;
    int verify;
    if (!PyArg_ParseTuple(args, "OOp:transfer_q", &ids, &arr, &verify)) return NULL;
    if (!PyList_CheckExact(ids)) Py_RETURN_FALSE;
    Py_buffer v;
    int flags = (verify ? PyBUF_CONTIG_RO : PyBUF_CONTIG) | PyBUF_FORMAT;
    if (PyObject_GetBuffer(arr, &v, flags) < 0) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(ids);
    int ok = v.format && !strcmp(v.format, "q") && v.ndim == 1 &&
             v.itemsize == sizeof(long long) && v.len % sizeof(long long) == 0 &&
             v.len / (Py_ssize_t)sizeof(long long) == n && PyBuffer_IsContiguous(&v, 'C');
    for (Py_ssize_t i = 0; ok && i < n; ++i) {
        PyObject *a = PyList_GET_ITEM(ids, i);
        if (!PyLong_CheckExact(a)) {
            ok = 0;
            break;
        }
        int overflow = 0;
        long long x = PyLong_AsLongLongAndOverflow(a, &overflow);
        if (overflow) {
            ok = 0;
            break;
        }
        char *p = (char *)v.buf + i * sizeof(x);
        if (verify) ok = !memcmp(p, &x, sizeof(x));
        else memcpy(p, &x, sizeof(x));
    }
    PyBuffer_Release(&v);
    return PyBool_FromLong(ok);
}


static inline int json_space(unsigned char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

static PyObject *parse_ids(PyObject *self, PyObject *raw) {
    if (!PyBytes_CheckExact(raw)) Py_RETURN_NONE;
    Py_ssize_t size = PyBytes_GET_SIZE(raw);
    const unsigned char *data = (const unsigned char *)PyBytes_AS_STRING(raw);
    if (size < 2 || data[0] != '[' || data[size - 1] != ']') Py_RETURN_NONE;
    const unsigned char *end = data + size - 1;
    Py_ssize_t count = 1;
    for (Py_ssize_t i = 1; i < size - 1; ++i) count += data[i] == ',';
    if (count > 1048576) Py_RETURN_NONE;
    PyObject *out = PyList_New(count);
    if (!out) return NULL;
    struct slot { long key; PyObject *value; };
    struct slot *slots = PyMem_Calloc(4096, sizeof(*slots));
    if (!slots) {
        Py_DECREF(out);
        return PyErr_NoMemory();
    }
    const unsigned char *p = data + 1;
    for (Py_ssize_t i = 0; i < count; ++i) {
        while (p < end && json_space(*p)) ++p;
        if (p == end || *p < '0' || *p > '9') goto fallback;
        const unsigned char *start = p;
        long n = *p++ - '0';
        if (n) {
            while (p < end && *p >= '0' && *p <= '9') {
                if (p - start >= 9) goto fallback;
                n = n * 10 + (*p++ - '0');
            }
        }
        while (p < end && json_space(*p)) ++p;
        if (i + 1 < count) {
            if (p == end || *p++ != ',') goto fallback;
        } else if (p != end) goto fallback;

        struct slot *slot = &slots[n & 4095];
        PyObject *item;
        if (slot->value && slot->key == n) {
            item = Py_NewRef(slot->value);
        } else {
            item = PyLong_FromLong(n);
            if (!item) goto error;
            slot->key = n;
            slot->value = item;
        }
        PyList_SET_ITEM(out, i, item);
    }
    PyMem_Free(slots);
    return out;
fallback:
    PyMem_Free(slots);
    Py_DECREF(out);
    Py_RETURN_NONE;
error:
    PyMem_Free(slots);
    Py_DECREF(out);
    return NULL;
}

static PyMethodDef methods[] = {
    {"parse_ids", parse_ids, METH_O, NULL},
    {"transfer_q", transfer_q, METH_VARARGS, NULL},
    {"pack_q", pack_q, METH_O, NULL},
    {"is_flat", is_flat, METH_O, NULL},
    {"pack_ids", pack_ids, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_steering_ids", NULL, -1, methods};
PyMODINIT_FUNC PyInit__steering_ids(void) { return PyModule_Create(&module); }
