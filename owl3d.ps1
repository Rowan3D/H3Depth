# Presses the buttons of the Owl3D app (SBS Mode: format, Start, Stop) through Windows' accessibility interface, the way a
# screen reader does. Used by shift3d.py. Prints one line of JSON.
# If Owl3D wasn't open, its window is never seen: fully transparent while the buttons are pressed (a hidden window's page
# can't be read), hidden the rest of the time, and closed again after Stop. A window the user has open is left alone.
param([ValidateSet('start','stop')][string]$Do, [string]$App = '', [string]$Format = '')
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$A = [System.Windows.Automation.AutomationElement]; $Below = [System.Windows.Automation.TreeScope]::Descendants
$Invoke = [System.Windows.Automation.InvokePattern]::Pattern; $Select = [System.Windows.Automation.SelectionItemPattern]::Pattern
$Kind = [System.Windows.Automation.ControlType]
$Walk = [System.Windows.Automation.TreeWalker]::RawViewWalker
$Formats = 'Auto', 'Half side-by-side', 'Full side-by-side', 'Top-bottom'

Add-Type @'
using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Text;
public static class Owl {
  delegate bool Each(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] static extern bool EnumWindows(Each f, IntPtr l);
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassNameW(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll", EntryPoint = "GetWindowLongPtrW")] static extern IntPtr GetLong(IntPtr h, int i);
  [DllImport("user32.dll", EntryPoint = "SetWindowLongPtrW")] static extern IntPtr SetLong(IntPtr h, int i, IntPtr v);
  [DllImport("user32.dll")] static extern bool SetLayeredWindowAttributes(IntPtr h, uint key, byte alpha, uint flags);
  [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int how);
  [DllImport("user32.dll")] static extern bool PostMessageW(IntPtr h, uint m, IntPtr w, IntPtr l);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  const long Glass = 0x80000 | 0x80 | 0x20;                 // layered, not on the taskbar, clicks go through
  public static IntPtr Find(int[] pids) {
    var set = new HashSet<int>(pids); var found = IntPtr.Zero;
    EnumWindows((h, l) => { uint p; GetWindowThreadProcessId(h, out p); if (!set.Contains((int)p)) return true;
      var c = new StringBuilder(64); GetClassNameW(h, c, 64); if (c.ToString() != "Chrome_WidgetWin_1") return true;
      found = h; return false; }, IntPtr.Zero);
    return found;
  }
  public static void Clear(IntPtr h) { SetLong(h, -20, new IntPtr(GetLong(h, -20).ToInt64() | Glass)); SetLayeredWindowAttributes(h, 0, 0, 2); }
  static void Solid(IntPtr h) { SetLayeredWindowAttributes(h, 0, 255, 2); SetLong(h, -20, new IntPtr(GetLong(h, -20).ToInt64() & ~Glass)); }
  public static void Open(IntPtr h) { Clear(h); ShowWindow(h, 4); }
  // minimised, hidden and solid again: opening Owl3D by its shortcut then restores it like any minimised window
  public static void Hide(IntPtr h) { ShowWindow(h, 7); ShowWindow(h, 0); Solid(h); }
  public static void Reveal(IntPtr h) { ShowWindow(h, 0); Solid(h); ShowWindow(h, 4); }
  public static void Close(IntPtr h) { PostMessageW(h, 0x10, IntPtr.Zero, IntPtr.Zero); }
}
'@
$Mine = $false                                              # the window is ours to hide and close
$Hwnd = [IntPtr]::Zero

function Write-Result($o) {
    if ($Mine -and $Hwnd -ne [IntPtr]::Zero) {
        if (-not $o.ok) { [Owl]::Reveal($Hwnd) } elseif ($Do -eq 'stop') { [Owl]::Hide($Hwnd); [Owl]::Close($Hwnd) } else { [Owl]::Hide($Hwnd) }
    }
    [Console]::Out.WriteLine(($o | ConvertTo-Json -Compress)); exit 0 }
function Get-Until([double]$seconds, [scriptblock]$what) {
    $end = [DateTime]::Now.AddSeconds($seconds)
    do { $r = & $what; if ($r) { return $r }; Start-Sleep -Milliseconds 200 } while ([DateTime]::Now -lt $end)
}
function Get-App {
    $p = @(Get-Process Owl3D -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    if (-not $p) { return }
    $h = [Owl]::Find([int[]]$p)
    if ($h -eq [IntPtr]::Zero) { return }
    if ($Mine -and $script:Hwnd -ne $h) { [Owl]::Clear($h) }                 # before it first shows
    $script:Hwnd = $h
    try { $A::FromHandle($h) } catch { }                                    # just being made: not readable yet
}
function Get-Part($win, [string]$name, $type = $null) {
    $c = New-Object System.Windows.Automation.PropertyCondition($A::NameProperty, $name)
    if ($type) { $c = New-Object System.Windows.Automation.AndCondition($c, (New-Object System.Windows.Automation.PropertyCondition($A::ControlTypeProperty, $type))) }
    $win.FindFirst($Below, $c)
}
function Invoke-Part($e) {                                  # the element itself, or the row around a text
    $o = $null
    for ($i = 0; $e -and $i -lt 4; $i++) {
        if ($e.TryGetCurrentPattern($Invoke, [ref]$o)) { $o.Invoke(); return $true }
        $e = $Walk.GetParent($e)
    }
    $false
}
function Get-Engine { Get-Process display-mirror -ErrorAction SilentlyContinue | Select-Object -First 1 }
function Get-Format($win) {
    foreach ($f in $Formats) {
        $o = $null; $e = Get-Part $win $f $Kind::RadioButton
        if ($e -and $e.TryGetCurrentPattern($Select, [ref]$o) -and $o.Current.IsSelected) { return $f }
    }
    ''
}
function Set-Format($win, [string]$format, [double]$steady = 0) {
    # steady: seconds it has to stay so; while it starts, Owl3D sets its saved format once more
    $end = [DateTime]::Now.AddSeconds(8 + $steady); $since = $null
    while ([DateTime]::Now -lt $end) {
        if ((Get-Format $win) -eq $format) {
            if (-not $since) { $since = [DateTime]::Now }
            if (([DateTime]::Now - $since).TotalSeconds -ge $steady) { return $true }
        } else {
            $since = $null
            [void](Invoke-Part (Get-Part $win $format $Kind::RadioButton))
        }
        Start-Sleep -Milliseconds 150
    }
    $false
}

try {
    $before = Get-App
    if (-not $before) {
        if ($Do -eq 'stop' -and -not (Get-Engine)) { Write-Result @{ ok = $true } }
        $Mine = $true
        Start-Process $App
        [void](Get-Until 40 { Get-App })
    } elseif (-not [Owl]::IsWindowVisible($Hwnd)) {
        $Mine = $true
        if ($Do -eq 'stop' -and -not (Get-Engine)) { Write-Result @{ ok = $true } }
        [Owl]::Open($Hwnd)
    }
    $win = Get-Until 40 { $w = Get-App; if ($w -and [Owl]::IsWindowVisible($Hwnd) -and (Get-Part $w 'SBS Mode')) { $w } }
    if (-not $win) { Write-Result @{ ok = $false; error = "Owl3D is open, but its SBS Mode page wasn't found. Is it signed in, and set to English?" } }
    [void](Invoke-Part (Get-Part $win 'SBS Mode'))
    if (-not (Get-Until 8 { Get-Part $win 'Half side-by-side' $Kind::RadioButton })) {
        Write-Result @{ ok = $false; error = "Owl3D's SBS Mode page looks different from the version this was made for (2.8)." }
    }
    # the format only changes while SBS Mode runs: set it after Start, and put the old one back before Stop
    if ($Do -eq 'stop') {
        if (-not (Get-Engine)) { Write-Result @{ ok = $true } }
        if ($Format) { [void](Set-Format $win $Format) }
        [void](Invoke-Part (Get-Until 4 { Get-Part $win 'Stop' $Kind::Button }))
        if (Get-Until 12 { -not (Get-Engine) }) { Write-Result @{ ok = $true } }
        Write-Result @{ ok = $false; error = "Owl3D didn't stop. Hold ESC, or press Stop in Owl3D." }
    }
    if ((Get-Engine) -and -not (Get-Until 2 { Get-Part $win 'Stop' $Kind::Button })) {
        Write-Result @{ ok = $false; error = "Owl3D is busy with another 3D mode. Stop it there first." }
    }
    if (-not (Get-Engine)) {
        $b = Get-Until 10 { $x = Get-Part $win 'Start' $Kind::Button; if ($x -and $x.Current.IsEnabled) { $x } }
        if (-not $b) { Write-Result @{ ok = $false; error = "Owl3D's Start button can't be pressed right now. Check the Owl3D window." } }
        [void](Invoke-Part $b)
    }
    $p = Get-Until 40 { Get-Engine }
    if (-not $p -or -not (Get-Until 20 { Get-Part $win 'Stop' $Kind::Button })) { Write-Result @{ ok = $false; error = "Owl3D didn't start SBS Mode. Check the Owl3D window." } }
    $was = Get-Format $win
    if (-not (Set-Format $win $Format 2.5)) {
        [void](Invoke-Part (Get-Part $win 'Stop' $Kind::Button))
        Write-Result @{ ok = $false; error = "Couldn't set Owl3D's stereo format to $Format." }
    }
    Write-Result @{ ok = $true; was = $was; engine = $p.Id }
} catch { Write-Result @{ ok = $false; error = "Owl3D: $($_.Exception.Message)" } }
