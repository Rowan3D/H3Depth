"""Windows' own folder window, in a process of its own: python pick_folder.py <title> <where to start>
Prints the picked folder; exit code 1 when the window was closed without picking."""
import ctypes
import sys
import uuid
from ctypes import HRESULT, POINTER, byref, c_void_p, wintypes as w

PICK_FOLDERS, REAL_FILES, KEEP_CWD, MUST_EXIST = 0x20, 0x40, 0x8, 0x800
CANCELLED = -2147023673                                                 # HRESULT of ERROR_CANCELLED


def guid(s):
    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)


def method(obj, index, *types):
    """a COM method by its place in the interface"""
    table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    f = ctypes.WINFUNCTYPE(HRESULT, c_void_p, *types)(table[index])
    return lambda *a: f(obj, *a)


def main(title, start):
    ole, shell, user = ctypes.OleDLL("ole32"), ctypes.OleDLL("shell32"), ctypes.WinDLL("user32")
    try:
        ctypes.OleDLL("shcore").SetProcessDpiAwareness(2)               # sharp text
    except OSError:
        pass
    ole.CoInitializeEx(None, 2)
    item_id = guid("43826d1e-e718-42ee-bc55-a1e261c37bfe")              # IShellItem
    dlg = c_void_p()
    ole.CoCreateInstance(byref(guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")), None, 1, byref(guid("d57c7288-d4ad-4768-be02-9d969532d960")),
                         byref(dlg))                                    # FileOpenDialog, IFileOpenDialog
    method(dlg, 9, w.DWORD)(PICK_FOLDERS | REAL_FILES | KEEP_CWD | MUST_EXIST)
    method(dlg, 17, w.LPCWSTR)(title)
    method(dlg, 18, w.LPCWSTR)("Allow this folder")
    if start:
        try:
            item = c_void_p()
            shell.SHCreateItemFromParsingName(w.LPCWSTR(start), None, byref(item_id), byref(item))
            method(dlg, 12, c_void_p)(item)
        except OSError:
            pass
    user.CreateWindowExW.restype = w.HWND
    user.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, *[ctypes.c_int] * 4, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
    x, y = user.GetSystemMetrics(0) // 2, user.GetSystemMetrics(1) // 2
    owner = user.CreateWindowExW(0x8 | 0x80, "STATIC", title, 0x80000000, x, y, 0, 0, None, None, None, None)    # topmost: over the browser
    user.SetForegroundWindow(w.HWND(owner))
    try:
        method(dlg, 3, w.HWND)(owner)
    except OSError as e:
        if e.winerror == CANCELLED:
            return 1
        raise
    item, name = c_void_p(), w.LPWSTR()
    method(dlg, 20, POINTER(c_void_p))(byref(item))
    method(item, 5, ctypes.c_uint, POINTER(w.LPWSTR))(0x80058000, byref(name))      # its path in the file system
    sys.stdout.buffer.write(name.value.encode("utf-8"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:3]))
    except OSError as problem:
        print(problem, file=sys.stderr)
        sys.exit(2)
