#!/bin/sh
# Translate the PlusCal specs and model-check them with TLC.
#   TLA2TOOLS=/path/to/tla2tools.jar [JAVA=/path/to/java] ./run.sh [Pool|Batcher|SessionCache|Session ...]
# tla2tools.jar: https://github.com/tlaplus/tlaplus/releases (1.7.4 or later: TLC 2.19); Java 11+.
# Every <Module>.cfg must pass. Every <Module>_bug*.cfg is a deliberately broken variant and must
# fail with the error its `\* expect:` line names — that the model can see the bug is part of the
# check. (<Module>_big.cfg is a larger configuration of the same spec, run by hand.)
set -u
cd "$(dirname "$0")"
JAVA=${JAVA:-java}
JAR=${TLA2TOOLS:?set TLA2TOOLS to the path of tla2tools.jar}
tlc() { "$JAVA" -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -cleanup -config "$1" "$2" > "$3" 2>&1; }
status=0
for m in ${*:-Pool Batcher SessionCache Session}; do
  "$JAVA" -cp "$JAR" pcal.trans -nocfg "$m.tla" > "$m.trans.log" 2>&1 || { echo "$m: PlusCal translation failed"; cat "$m.trans.log"; status=1; continue; }
  if tlc "$m.cfg" "$m.tla" "$m.tlc.log"; then
    echo "$m: ok  ($(grep -o '[0-9,]* distinct states found' "$m.tlc.log" | tail -1))"
  else
    echo "$m: FAILED (see $m.tlc.log)"; status=1
  fi
  for cfg in "$m"_bug*.cfg; do
    [ -f "$cfg" ] || continue
    v=${cfg%.cfg}
    want=$(sed -n 's/^\\\* expect: //p' "$cfg" | head -1)
    if tlc "$cfg" "$m.tla" "$v.tlc.log"; then
      echo "$v: no violation found, the model is blind to the bug"; status=1
    elif [ -n "$want" ] && ! grep -q -F "$want" "$v.tlc.log"; then
      echo "$v: failed, but not with \"$want\"  ($(grep -m1 -o 'Error: .*' "$v.tlc.log" | cut -c1-80))"; status=1
    else
      echo "$v: violation found as expected  ($(grep -m1 -o 'Error: .*' "$v.tlc.log" | cut -c1-80))"
    fi
  done
done
exit $status
