# shared helper for the Colab runners: create the session only if the server does not list it
C=$HOME/.venvs/colab-cli/bin/colab
ensure_session() {
  $C sessions 2>&1 | grep -qw rl || $C new -s rl --gpu T4
}
