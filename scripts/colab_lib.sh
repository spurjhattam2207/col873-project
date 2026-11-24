# shared helper for the Colab runners: create the session only if the server does not list it;
# when Colab has no T4 to assign ("Service Unavailable") wait 20 minutes and try again, up to 12 times
C=$HOME/.venvs/colab-cli/bin/colab
ensure_session() {
  $C sessions 2>&1 | grep -qw rl && return 0
  for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
    $C new -s rl --gpu T4 2>&1 | tail -2 && $C sessions 2>&1 | grep -qw rl && return 0
    echo "[runner] no T4 available, waiting 20 minutes (try $try)"; sleep 1200
  done
  return 1
}
