; Kain AI installer (NSIS 3). Built by scripts/build_windows_portable.py, which passes
; /DPAYLOAD=<folder with python\ app\ kain.ico> /DOUTFILE=<setup exe> /DVERSION=<x.y.z>
Unicode true
SetCompressor /SOLID lzma
!include "MUI2.nsh"

Name "Kain AI"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\Kain AI"
InstallDirRegKey HKCU "Software\Kain AI" "InstallDir"
RequestExecutionLevel user
BrandingText "Kain AI ${VERSION}"

!define MUI_ICON "${PAYLOAD}\kain.ico"
!define MUI_UNICON "${PAYLOAD}\kain.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchKain
!define MUI_FINISHPAGE_RUN_TEXT "افتح Kain AI الآن"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Arabic"
!insertmacro MUI_LANGUAGE "English"

Function LaunchKain
  Exec '"$INSTDIR\python\pythonw.exe" "$INSTDIR\app\run_desktop.py"'
FunctionEnd

!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\KainAI"

Section "Kain AI" SecMain
  SectionIn RO
  ; replace the program files (user data in %LOCALAPPDATA%\Kain AI is not touched)
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD}\*.*"

  CreateShortcut "$DESKTOP\Kain AI.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\run_desktop.py"' "$INSTDIR\kain.ico" 0
  CreateDirectory "$SMPROGRAMS\Kain AI"
  CreateShortcut "$SMPROGRAMS\Kain AI\Kain AI.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\run_desktop.py"' "$INSTDIR\kain.ico" 0
  CreateShortcut "$SMPROGRAMS\Kain AI\Uninstall Kain AI.lnk" "$INSTDIR\Uninstall.exe"

  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\Kain AI" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "Kain AI"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "Publisher" "Kain AI"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\kain.ico"
  WriteRegStr HKCU "${UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\Kain AI.lnk"
  RMDir /r "$SMPROGRAMS\Kain AI"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  Delete "$INSTDIR\kain.ico"
  Delete "$INSTDIR\Kain AI (console).bat"
  Delete "$INSTDIR\README.txt"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST}"
  DeleteRegKey HKCU "Software\Kain AI"
  ; chats, API keys and projects stay in %LOCALAPPDATA%\Kain AI
SectionEnd
