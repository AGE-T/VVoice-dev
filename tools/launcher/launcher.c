/* VibeVoice Studio.exe: the application itself, with its own Python inside
   the process (runtime\python311.dll). Nothing has to be installed.
   Built by tools/build.py. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

#define TITLE L"VibeVoice Studio"
#define ROOM 32768
static wchar_t root[ROOM], text[ROOM];

static const char *START =
    "import sys\n"
    "try:\n"
    "    from vibevoice.main import main\n"
    "    code = main()\n"
    "except SystemExit as e:\n"
    "    code = e.code if isinstance(e.code, int) else 0\n"
    "except BaseException as e:\n"
    "    import ctypes, os, tempfile, traceback\n"
    "    path = os.path.join(tempfile.gettempdir(), 'VibeVoice Studio error.txt')\n"
    "    with open(path, 'w', encoding='utf-8') as f:\n"
    "        traceback.print_exc(file=f)\n"
    "    ctypes.windll.user32.MessageBoxW(None, f'The application could not start: {e}\\n\\nDetails: {path}',\n"
    "                                     'VibeVoice Studio', 16)\n"
    "    code = 1\n"
    "import os, logging\n"
    "logging.shutdown()\n"
    "os._exit(code or 0)\n";      /* no waiting for the graphics driver to unload */

static int fail(const wchar_t *what)
{
    _snwprintf_s(text, ROOM, _TRUNCATE, L"%s\n\nInstall VibeVoice Studio again.", what);
    MessageBoxW(NULL, text, TITLE, MB_ICONERROR);
    return 1;
}

static const wchar_t *in_root(const wchar_t *name)
{
    _snwprintf_s(text, ROOM, _TRUNCATE, L"%s\\%s", root, name);
    return text;
}

#define GET(name) decltype_##name name##_ = (decltype_##name)GetProcAddress(python, #name); \
    if (!name##_) return fail(L"python311.dll is damaged.")
typedef void (*decltype_PyPreConfig_InitIsolatedConfig)(PyPreConfig *);
typedef PyStatus (*decltype_Py_PreInitialize)(const PyPreConfig *);
typedef void (*decltype_PyConfig_InitIsolatedConfig)(PyConfig *);
typedef PyStatus (*decltype_PyConfig_SetString)(PyConfig *, wchar_t **, const wchar_t *);
typedef PyStatus (*decltype_PyWideStringList_Append)(PyWideStringList *, const wchar_t *);
typedef PyStatus (*decltype_Py_InitializeFromConfig)(const PyConfig *);
typedef int (*decltype_PyStatus_Exception)(PyStatus);
typedef int (*decltype_PyRun_SimpleString)(const char *);   /* a macro in Python.h */
#undef PyRun_SimpleString

int WINAPI wWinMain(HINSTANCE self, HINSTANCE before, PWSTR line, int show)
{
    /* The C++ library of Microsoft first: the packages bring older ones. */
    static const wchar_t *first[] = {L"vcruntime140.dll", L"vcruntime140_1.dll", L"msvcp140.dll",
                                     L"msvcp140_1.dll", L"msvcp140_2.dll", L"python3.dll"};
    static const wchar_t *paths[] = {L"runtime\\python311.zip", L"runtime\\DLLs", L"runtime\\packages", L"app"};
    HMODULE python;
    PyPreConfig early;
    PyConfig config;
    int i;

    (void)self; (void)before; (void)line; (void)show;
    SetErrorMode(SEM_FAILCRITICALERRORS);
    if (!GetModuleFileNameW(NULL, root, ROOM)) return 1;
    *wcsrchr(root, L'\\') = 0;

    /* A second start shows the window that is already open. */
    CreateMutexW(NULL, FALSE, L"VibeVoiceStudio");       /* the installer looks for it too */
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND window = FindWindowW(NULL, TITLE);
        if (window) {
            if (IsIconic(window)) ShowWindow(window, SW_RESTORE);
            SetForegroundWindow(window);
        }
        return 0;
    }

    python = LoadLibraryExW(in_root(L"runtime\\python311.dll"), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!python) return fail(L"A file is missing: runtime\\python311.dll");
    for (i = 0; i < (int)(sizeof first / sizeof *first); i++) {
        wchar_t name[64];
        _snwprintf_s(name, 64, _TRUNCATE, L"runtime\\%s", first[i]);
        LoadLibraryExW(in_root(name), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    {
        GET(PyPreConfig_InitIsolatedConfig); GET(Py_PreInitialize); GET(PyConfig_InitIsolatedConfig);
        GET(PyConfig_SetString); GET(PyWideStringList_Append); GET(Py_InitializeFromConfig);
        GET(PyStatus_Exception); GET(PyRun_SimpleString);

        PyPreConfig_InitIsolatedConfig_(&early);
        early.utf8_mode = 1;
        if (PyStatus_Exception_(Py_PreInitialize_(&early))) return fail(L"Python could not start.");
        PyConfig_InitIsolatedConfig_(&config);
        config.write_bytecode = 0;
        config.site_import = 0;
        config.module_search_paths_set = 1;
        PyConfig_SetString_(&config, &config.program_name, in_root(L"VibeVoice Studio.exe"));
        PyConfig_SetString_(&config, &config.executable, in_root(L"VibeVoice Studio.exe"));
        PyConfig_SetString_(&config, &config.home, in_root(L"runtime"));
        for (i = 0; i < (int)(sizeof paths / sizeof *paths); i++)
            PyWideStringList_Append_(&config.module_search_paths, in_root(paths[i]));
        PyWideStringList_Append_(&config.argv, in_root(L"VibeVoice Studio.exe"));
        if (PyStatus_Exception_(Py_InitializeFromConfig_(&config))) return fail(L"Python could not start.");
        return PyRun_SimpleString_(START);
    }
}
