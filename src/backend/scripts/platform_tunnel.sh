#!/usr/bin/env bash
# The remote directory must be owned by the SSH user with setgid for the Nginx group.
# Use a different socket per SSH connection. A stale sshd cannot block the next bind.
set -euo pipefail
host="${1:?SSH user@host required}"
identity="${2:?SSH identity file required}"
port="${3:-18091}"
[[ $port =~ ^[0-9]{1,5}$ && $host != -* ]] || exit 2
dir=/var/lib/nginx/lightmem-v2
instance=$(cat /proc/sys/kernel/random/uuid)
socket="$dir/api-$instance.sock"
# Prefer an operator-configured HTTP CONNECT route if the direct uplink
# is unstable. Keep a direct route available when the local proxy is gone.
route=()
if [[ -n ${LIGHTMEM_TUNNEL_HTTP_PROXY:-} && -x /usr/bin/nc ]]; then
    if [[ ! $LIGHTMEM_TUNNEL_HTTP_PROXY =~ ^127[.]0[.]0[.]1:([0-9]{1,5})$ ]]; then
        echo 'Expected a loopback proxy address' >&2
        exit 2
    fi
    port_proxy=${BASH_REMATCH[1]}
    if /usr/bin/nc -z -w2 127.0.0.1 "$port_proxy"; then
        route=(-o "ProxyCommand=/usr/bin/nc -X connect -x $LIGHTMEM_TUNNEL_HTTP_PROXY %h %p")
    fi
fi
exec /usr/bin/ssh "${route[@]}" -T -i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes \
  -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes -R "$socket:127.0.0.1:$port" "$host" \
  "cd $dir && socket=$socket bash -se" <<'REMOTE'
set -eu
: "${socket:?}"
trap 'rm -f "$socket" "$socket.next"' EXIT
chmod 660 "$socket"
check_backend() {
    curl -fsS --max-time 8 --unix-socket "$socket" http://localhost/v2/health >/dev/null
}
check_backend
ln -s "$socket" "$socket.next"
mv -Tf "$socket.next" api.sock
while sleep 10; do
    check_backend || { sleep 3; check_backend; }
done
REMOTE
