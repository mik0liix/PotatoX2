#!/bin/bash
# Makes pcsx2/ee2/hotorder.txt: the functions of the PS2 runtime subsystems in pipeline order (EE core and
# events, memory and hardware registers, DMA, VIF, VU, GIF, GS side, IOP), by object file, for lld's
# --symbol-ordering-file. Game independent: no profile, only which files the runtime is in.
# Usage: hotorder.sh <llvm-nm> <PCSX2.dir of a build (CMakeFiles/PCSX2.dir)>  > pcsx2/ee2/hotorder.txt
NM=$1; O=$2
FILES="R5900 Counters COP0 ee2/Ee2 vtlb Memory Hw HwRead HwWrite Dmac Vif Vif1_Dma Vif0_Dma Vif1_MFIFO Vif_Transfer Vif_Codes Vif_Unpack arm64/Vif_Dynarec arm64/Vif_UnpackNEON MTVU VU0 VU0micro VUmicro VUmicroMem VUops Gif Gif_Unit MTGS GS R3000A IopCounters IopDma IopHw SIO/Sio SPU2/Dma"
for f in $FILES; do
	"$NM" --defined-only -p "$O/$f.cpp.o" 2>/dev/null | awk '$2 ~ /^[Tt]$/ {print $3}'
done | awk '!seen[$0]++'
