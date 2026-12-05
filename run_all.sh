#!/usr/bin/env bash
# Shortcut: the pipeline entry point is main/run_all.sh (same options).
exec bash "$(dirname "$0")/main/run_all.sh" "$@"
