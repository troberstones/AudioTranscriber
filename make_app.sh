#!/bin/bash
# Installs AudioTranscriber.app into /Applications (macOS). Re-run if this folder moves.
set -e
cd "$(dirname "$0")"
dir="$PWD"
app=/Applications/AudioTranscriber.app
[ -w /Applications ] || { mkdir -p ~/Applications; app=~/Applications/AudioTranscriber.app; }
osacompile -o "$app" - <<APPLESCRIPT
do shell script "cd " & quoted form of "$dir" & " && export PATH=/opt/homebrew/bin:/usr/local/bin:\$PATH && (venv/bin/python gui.py > ~/Library/Logs/AudioTranscriber.log 2>&1 || osascript -e 'display alert \"AudioTranscriber stopped with an error\" message \"See ~/Library/Logs/AudioTranscriber.log\"') > /dev/null 2>&1 &"
APPLESCRIPT
# Replace the stock script icon. Assets.car would override applet.icns.
cp assets/icon.icns "$app/Contents/Resources/applet.icns"
rm -f "$app/Contents/Resources/Assets.car"
/usr/libexec/PlistBuddy -c 'Delete :CFBundleIconName' "$app/Contents/Info.plist" 2>/dev/null || true
codesign --force --sign - "$app"
touch "$app"
echo "Installed $app"
