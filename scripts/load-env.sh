# shellcheck shell=bash
# Load machine-specific settings for this repository's scripts from <repo>/.env (see .env.example).
# Source it from a script: source "<repo>/scripts/load-env.sh"
# Lines are KEY=value; blank lines and lines starting with # are skipped. Values are taken literally (no quotes,
# no $VAR expansion). A variable already set in the environment is never overridden, so command-line settings win.
# MCTS_ENV_FILE points to another file.
_mcts_env_file=${MCTS_ENV_FILE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.env}
if [ -f "$_mcts_env_file" ]; then
  while IFS= read -r _mcts_line || [ -n "$_mcts_line" ]; do
    case $_mcts_line in
      '' | '#'*) continue ;;
    esac
    _mcts_key=${_mcts_line%%=*}
    if [[ $_mcts_line != *=* || ! $_mcts_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "load-env: skipping malformed line in $_mcts_env_file: $_mcts_line" >&2
      continue
    fi
    if [ -z "${!_mcts_key+set}" ]; then
      export "$_mcts_key=${_mcts_line#*=}"
    fi
  done <"$_mcts_env_file"
fi
unset _mcts_env_file _mcts_line _mcts_key
