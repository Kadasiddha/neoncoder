#!/bin/sh
# Ask a question about a code repository, fully offline: packs the repo's
# text files into one prompt and runs neoncoder on it.
#
#   tools/ask_repo.sh -m model.gguf [-d repo_dir] [-i 'src/*'] [-c context]
#                     [-n max_tokens] [--draft draft.gguf] [--dry-run] "question"
#
# Files come from `git ls-files` (or `find` outside a git repo). Binary files,
# lock files and files over 64 KB are skipped; files are added smallest first
# until the context budget (about 3 characters per token, leaving room for
# the answer) is used up. -i (repeatable) keeps only paths matching a shell
# pattern, e.g. -i 'src/*' -i '*.md'. --dry-run prints the packed prompt.
set -eu

die() { echo "ask_repo: $*" >&2; exit 1; }

here=$(cd "$(dirname "$0")/.." && pwd)
bin="$here/neoncoder"
model="" dir="." ctx=16384 n=512 draft="" dry=0 include=""
nl='
'
while [ $# -gt 0 ]; do
    case $1 in
        -m) model=$2; shift 2 ;;
        -d) dir=$2; shift 2 ;;
        -i) include="$include$2$nl"; shift 2 ;;
        -c) ctx=$2; shift 2 ;;
        -n) n=$2; shift 2 ;;
        --draft) draft=$2; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) die "unknown option $1" ;;
        *) break ;;
    esac
done
[ $# -eq 1 ] || die "give one question (see --help)"
question=$1
[ "$dry" = 1 ] || [ -n "$model" ] || die "-m model.gguf is required"
[ "$dry" = 1 ] || [ -x "$bin" ] || die "build neoncoder first (make)"
[ -d "$dir" ] || die "no such directory: $dir"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

# Candidate files, relative to the repo, with their sizes.
cd "$dir"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git ls-files -z | tr '\0' '\n'
else
    find . -type f ! -path '*/.*' | sed 's|^\./||'
fi | while IFS= read -r f; do
    [ -f "$f" ] || continue
    if [ -n "$include" ]; then
        match=0
        while IFS= read -r pat; do
            [ -n "$pat" ] || continue
            # shellcheck disable=SC2254
            case $f in $pat) match=1 ;; esac
        done <<EOF_PATTERNS
$include
EOF_PATTERNS
        [ "$match" = 1 ] || continue
    fi
    case $f in
        *.lock|*-lock.json|*.min.js|*.svg|*.png|*.jpg|*.jpeg|*.gif|*.pdf|*.gguf|*.bin|*.npy|*.zip|*.gz) continue ;;
    esac
    size=$(wc -c <"$f" | tr -d ' ')
    [ "$size" -gt 0 ] && [ "$size" -le 65536 ] || continue
    # Skip binary files: anything containing a NUL byte.
    if [ "$(head -c 8192 "$f" | tr -d '\000' | wc -c | tr -d ' ')" != "$(head -c 8192 "$f" | wc -c | tr -d ' ')" ]; then
        continue
    fi
    printf '%s\t%s\n' "$size" "$f"
done | sort -n >"$tmp/files"

# Budget in characters: the context minus room for the answer and the question.
budget=$(( (ctx - n - 256) * 3 - ${#question} ))
[ "$budget" -gt 0 ] || die "context -c $ctx is too small for -n $n"

used=0 kept=0 skipped=0
: >"$tmp/body"
while IFS="$(printf '\t')" read -r size f; do
    cost=$((size + ${#f} + 16))
    if [ $((used + cost)) -gt "$budget" ]; then
        skipped=$((skipped + 1))
        continue
    fi
    printf '=== %s ===\n' "$f" >>"$tmp/body"
    cat "$f" >>"$tmp/body"
    printf '\n\n' >>"$tmp/body"
    used=$((used + cost))
    kept=$((kept + 1))
done <"$tmp/files"
[ "$kept" -gt 0 ] || die "no text files found in $dir"

{
    printf 'Below are the files of a code repository'
    [ "$skipped" -gt 0 ] && printf ' (%d larger files left out to fit the context)' "$skipped"
    printf '. Answer the question after them, citing file names.\n\n'
    cat "$tmp/body"
    printf 'Question: %s\n' "$question"
} >"$tmp/prompt"

echo "ask_repo: $kept files ($used characters) packed, $skipped left out" >&2
if [ "$dry" = 1 ]; then
    cat "$tmp/prompt"
    exit 0
fi
cd - >/dev/null
set -- -m "$model" --chat -f "$tmp/prompt" -c "$ctx" -n "$n"
[ -n "$draft" ] && set -- "$@" --draft "$draft"
"$bin" "$@"
