#!/bin/bash
# Double-click this file to open the chat in your browser.
# (Or run it from Terminal: ./start-chat.command)

cd "$(dirname "$0")/chat" || exit 1
PORT=8765
URL="http://localhost:$PORT"

# Start Ollama if it isn't running yet.
if ! curl -s --max-time 2 http://localhost:11434/api/version >/dev/null; then
  echo "Starting Ollama..."
  open -a Ollama
  for _ in $(seq 1 20); do
    curl -s --max-time 1 http://localhost:11434/api/version >/dev/null && break
    sleep 1
  done
fi

# If the chat is already running, just open it.
if curl -s --max-time 1 "$URL" >/dev/null; then
  open "$URL"
  exit 0
fi

(sleep 1 && open "$URL") &
echo "Chat is running at $URL"
echo "Keep this window open while you chat. Close it (or press Ctrl+C) to stop."
exec python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1
