set -eu
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
fetch(){
 name=$1
 repo=$2
 include=$3
 revision=$4
 for i in 1 2 3 4; do
   if [ ! -e "$name/.git" ]; then git clone -q --depth=1 https://huggingface.co/datasets/$repo "$name" || { sleep 5; continue; }; fi
   if [[ $(git -C "$name" rev-parse HEAD) != "$revision" ]]; then
     git -C "$name" fetch -q --depth=1 origin "$revision" && git -C "$name" checkout -q --detach "$revision" || continue
   fi
   git -C "$name" -c lfs.concurrenttransfers=10 lfs pull --include="$include" && { touch "$name.ok";return; }
   sleep 12
 done
 return 1
}
fetch olm allenai/olmOCR-bench 'bench_data/**' 54a96a6fb6a2bd3b297e59869491db4d3625b711 >olm.log 2>&1 &
fetch parse llamaindex/ParseBench-2 '*/*.pdf,*/*.jpg,*/*.test.json' 66b3830444683607d68ac247b4b0295e101dcc4c >parse.log 2>&1 &
fetch omni opendatalab/OmniDocBench 'images/**' aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec >omni.log 2>&1 &
wait
