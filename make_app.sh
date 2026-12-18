#!/bin/bash
# Builds AudioTranscriber.app (macOS). Re-run if this folder moves.
set -e
cd "$(dirname "$0")"
dir="$PWD"
osacompile -o AudioTranscriber.app - <<APPLESCRIPT
do shell script "cd " & quoted form of "$dir" & " && export PATH=/opt/homebrew/bin:/usr/local/bin:\$PATH && (venv/bin/python gui.py > ~/Library/Logs/AudioTranscriber.log 2>&1 || osascript -e 'display alert \"AudioTranscriber stopped with an error\" message \"See ~/Library/Logs/AudioTranscriber.log\"') > /dev/null 2>&1 &"
APPLESCRIPT
echo "Built $dir/AudioTranscriber.app"
