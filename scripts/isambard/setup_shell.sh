#!/bin/bash
# A nicer interactive shell on Isambard-AI, without root. Run once on a login node:
#   bash scripts/isambard/setup_shell.sh && exec bash -l
#
# Installs into ~/.local (latest GitHub releases, built for this machine's CPU):
#   ble.sh    fish-style autosuggestions (accept with right arrow) and syntax highlighting for bash
#   starship  prompt: host, folder, git branch/status, Python venv, command duration, exit code
#   fzf       fuzzy search: Ctrl-R history, Ctrl-T files, Alt-C folders
#   zoxide    `z <part of a path>` jumps to folders you have visited
#   eza, bat, ripgrep (rg), fd   ll / lt (tree), cat with colour, fast grep and find; ls is untouched
# and adds a block to ~/.bashrc with aliases for this project and Slurm. Everything there runs
# only in interactive shells, so batch jobs are unaffected. Safe to run again (updates the tools).
# To undo: delete the block between the "pac-bayes shell" markers in ~/.bashrc.

set -euo pipefail

BIN="$HOME/.local/bin"
SHARE="$HOME/.local/share"
mkdir -p "$BIN" "$SHARE" "$HOME/.config"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

case "$(uname -m)" in
    aarch64 | arm64) ARCH='(aarch64|arm64)'; ARM=1 ;;
    x86_64 | amd64) ARCH='(x86_64|amd64)'; ARM=0 ;;
    *) echo "unsupported CPU $(uname -m)" >&2; exit 1 ;;
esac

# URL of the newest release asset of a GitHub repo for this CPU (Linux .tar.gz, musl preferred),
# read from the public release page (no GitHub API, which is often rate-limited or blocked).
asset_url() {
    local repo=$1 tag assets
    tag=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest")
    tag=${tag##*/}
    assets=$(curl -fsSL "https://github.com/$repo/releases/expanded_assets/$tag" |
        grep -oE 'href="/[^"]+/releases/download/[^"]+"' | cut -d'"' -f2 |
        grep -E "$ARCH" | grep -iE 'linux' | grep -E '\.tar\.gz$')
    { echo "$assets" | grep -m1 musl || echo "$assets" | grep -m1 -E 'gnu|linux'; } |
        sed 's|^|https://github.com|'
}

# Download a tool and copy the named executable(s) into ~/.local/bin. Tries the newest release;
# if the release page cannot be read, falls back to a pinned file (args 2 and 3: arm / x86 path).
install_bin() {
    local repo=$1 pin_arm=$2 pin_x86=$3; shift 3
    local url dir
    url=$(asset_url "$repo" 2>/dev/null) || true
    if [ -z "$url" ]; then
        url="https://github.com/$repo/releases/$([ "$ARM" = 1 ] && echo "$pin_arm" || echo "$pin_x86")"
    fi
    dir="$TMP/${repo##*/}"
    mkdir -p "$dir"
    if ! curl -fsSL "$url" | tar -xz -C "$dir"; then
        echo "  ! $repo: download failed ($url), skipped"; return 0
    fi
    for name in "$@"; do
        install -m 755 "$(find "$dir" -type f -name "$name" -perm -u+x | head -1)" "$BIN/$name"
    done
    echo "  ok $repo: ${url##*/}"
}

echo "Installing tools into $BIN"
install_bin starship/starship \
    latest/download/starship-aarch64-unknown-linux-musl.tar.gz \
    latest/download/starship-x86_64-unknown-linux-musl.tar.gz starship
install_bin junegunn/fzf \
    download/v0.56.3/fzf-0.56.3-linux_arm64.tar.gz \
    download/v0.56.3/fzf-0.56.3-linux_amd64.tar.gz fzf
install_bin ajeetdsouza/zoxide \
    download/v0.9.6/zoxide-0.9.6-aarch64-unknown-linux-musl.tar.gz \
    download/v0.9.6/zoxide-0.9.6-x86_64-unknown-linux-musl.tar.gz zoxide
install_bin eza-community/eza \
    latest/download/eza_aarch64-unknown-linux-gnu.tar.gz \
    latest/download/eza_x86_64-unknown-linux-musl.tar.gz eza
install_bin sharkdp/bat \
    download/v0.24.0/bat-v0.24.0-aarch64-unknown-linux-gnu.tar.gz \
    download/v0.24.0/bat-v0.24.0-x86_64-unknown-linux-musl.tar.gz bat
install_bin BurntSushi/ripgrep \
    download/14.1.1/ripgrep-14.1.1-aarch64-unknown-linux-gnu.tar.gz \
    download/14.1.1/ripgrep-14.1.1-x86_64-unknown-linux-musl.tar.gz rg
install_bin sharkdp/fd \
    download/v10.2.0/fd-v10.2.0-aarch64-unknown-linux-musl.tar.gz \
    download/v10.2.0/fd-v10.2.0-x86_64-unknown-linux-musl.tar.gz fd

echo "Installing ble.sh into $SHARE/blesh"
curl -fsSL https://github.com/akinomyoga/ble.sh/releases/download/nightly/ble-nightly.tar.xz |
    tar -xJ -C "$TMP"
bash "$TMP"/ble-nightly*/ble.sh --install "$SHARE" >/dev/null
echo "  ok ble.sh"

# Prompt: plain Unicode symbols, so no special font is needed on your laptop's terminal.
cat > "$HOME/.config/starship.toml" <<'EOF'
add_newline = true
format = "$username$hostname$directory$git_branch$git_status$python$cmd_duration$line_break$character"

[username]
show_always = true
format = "[$user]($style)"
style_user = "bold green"

[hostname]
ssh_only = false
format = "[@$hostname]($style) "
style = "bold green"

[directory]
truncation_length = 4
truncate_to_repo = false
style = "bold cyan"

[git_branch]
symbol = "⎇ "
style = "bold purple"

[git_status]
style = "bold yellow"

[python]
symbol = "py "
format = '[${symbol}(\($virtualenv\) )]($style)'
style = "yellow"

[cmd_duration]
min_time = 2000
format = "took [$duration]($style) "
style = "bold yellow"

[character]
success_symbol = "[❯](bold green)"
error_symbol = "[❯](bold red)"
EOF

# ~/.bashrc block (replaced on every run)
RC="$HOME/.bashrc"
touch "$RC"
sed -i '/^# >>> pac-bayes shell >>>$/,/^# <<< pac-bayes shell <<<$/d' "$RC"
cat >> "$RC" <<'EOF'
# >>> pac-bayes shell >>>
if [[ $- == *i* ]]; then
    export PATH="$HOME/.local/bin:$PATH"
    [ -f ~/.local/share/blesh/ble.sh ] && source ~/.local/share/blesh/ble.sh --noattach

    # history: big, shared between terminals, no duplicates
    HISTSIZE=100000; HISTFILESIZE=200000; HISTCONTROL=ignoreboth:erasedups
    shopt -s histappend checkwinsize

    command -v starship >/dev/null && eval "$(starship init bash)"
    command -v zoxide >/dev/null && eval "$(zoxide init bash)"
    command -v fzf >/dev/null && eval "$(fzf --bash 2>/dev/null)"
    export FZF_DEFAULT_COMMAND='fd --type f --hidden --exclude .git'
    export BAT_THEME="TwoDark"

    unalias ls 2>/dev/null || true   # ls stays the real ls (an eza alias broke ls -t)
    command -v eza >/dev/null && alias ll='eza -lh --git --group-directories-first' \
        lt='eza --tree --level=2'
    command -v bat >/dev/null && alias cat='bat --paging=never --style=plain'
    alias grep='grep --color=auto'

    # this project
    export PB="/projects/u6aes/amirafzali/PAC-Bayes"
    alias pb='cd "$PB"'
    alias pbsync='(cd "$PB" && bash scripts/isambard/sync_results.sh)'
    alias pbsubmit='(cd "$PB" && bash scripts/isambard/submit_all.sh)'
    pblog() { tail -n "${2:-40}" -f "$(ls -t "$PB"/logs/*"${1:-}"*.out | head -1)"; }  # pblog smoke

    # Slurm
    alias sq='squeue --me -o "%.10i %.12j %.2t %.10M %.10L %.6D %R"'
    alias sqw='watch -n 10 squeue --me'
    alias sacct1='sacct -X --starttime today -o JobID%14,JobName%14,State%12,Elapsed,ExitCode'

    [[ ${BLE_VERSION-} ]] && ble-attach
fi
# <<< pac-bayes shell <<<
EOF

# login shells (ssh) read ~/.bash_profile: make sure it loads ~/.bashrc
if ! grep -qs 'bashrc' "$HOME/.bash_profile"; then
    echo '[ -f ~/.bashrc ] && . ~/.bashrc' >> "$HOME/.bash_profile"
fi

echo
echo "Done. Start a new shell with:  exec bash -l"
echo "Try: type a past command's first letters (grey suggestion, right arrow accepts), Ctrl-R,"
echo "     z PAC, ll, sq, pblog loragt, pbsync"
