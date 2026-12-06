option casemap:none

EXTERN ViceBoxRecordPackClwb:PROC
EXTERN ViceBoxOriginalPackClwb:QWORD
PUBLIC ViceBoxPackClwbTrampoline

.code
ViceBoxPackClwbTrampoline PROC FRAME
    ; The title CALL already supplied the return address. Preserve state that
    ; the leaf CLWB helper did not clobber before invoking the diagnostic.
    pushfq
    .allocstack 8
    sub rsp, 460h
    .allocstack 460h
    .endprolog

    mov [rsp+420h], rax
    mov [rsp+428h], rcx
    mov [rsp+430h], rdx
    mov [rsp+438h], r8
    mov [rsp+440h], r9
    mov [rsp+448h], r10
    mov [rsp+450h], r11
    db 48h
    fxsave [rsp+220h] ; REX.W preserves 64-bit x87 instruction and data pointers.
    vmovdqu ymmword ptr [rsp+020h], ymm0
    vmovdqu ymmword ptr [rsp+040h], ymm1
    vmovdqu ymmword ptr [rsp+060h], ymm2
    vmovdqu ymmword ptr [rsp+080h], ymm3
    vmovdqu ymmword ptr [rsp+0a0h], ymm4
    vmovdqu ymmword ptr [rsp+0c0h], ymm5
    vmovdqu ymmword ptr [rsp+0e0h], ymm6
    vmovdqu ymmword ptr [rsp+100h], ymm7
    vmovdqu ymmword ptr [rsp+120h], ymm8
    vmovdqu ymmword ptr [rsp+140h], ymm9
    vmovdqu ymmword ptr [rsp+160h], ymm10
    vmovdqu ymmword ptr [rsp+180h], ymm11
    vmovdqu ymmword ptr [rsp+1a0h], ymm12
    vmovdqu ymmword ptr [rsp+1c0h], ymm13
    vmovdqu ymmword ptr [rsp+1e0h], ymm14
    vmovdqu ymmword ptr [rsp+200h], ymm15
    vzeroupper

    ; RCX and RDX already contain the original writeback arguments.
    mov r8, rdi
    mov r9, [rsp+468h]
    call ViceBoxRecordPackClwb

    db 48h
    fxrstor [rsp+220h]
    vmovdqu ymm0, ymmword ptr [rsp+020h]
    vmovdqu ymm1, ymmword ptr [rsp+040h]
    vmovdqu ymm2, ymmword ptr [rsp+060h]
    vmovdqu ymm3, ymmword ptr [rsp+080h]
    vmovdqu ymm4, ymmword ptr [rsp+0a0h]
    vmovdqu ymm5, ymmword ptr [rsp+0c0h]
    vmovdqu ymm6, ymmword ptr [rsp+0e0h]
    vmovdqu ymm7, ymmword ptr [rsp+100h]
    vmovdqu ymm8, ymmword ptr [rsp+120h]
    vmovdqu ymm9, ymmword ptr [rsp+140h]
    vmovdqu ymm10, ymmword ptr [rsp+160h]
    vmovdqu ymm11, ymmword ptr [rsp+180h]
    vmovdqu ymm12, ymmword ptr [rsp+1a0h]
    vmovdqu ymm13, ymmword ptr [rsp+1c0h]
    vmovdqu ymm14, ymmword ptr [rsp+1e0h]
    vmovdqu ymm15, ymmword ptr [rsp+200h]
    mov rax, [rsp+420h]
    mov rcx, [rsp+428h]
    mov rdx, [rsp+430h]
    mov r8, [rsp+438h]
    mov r9, [rsp+440h]
    mov r10, [rsp+448h]
    mov r11, [rsp+450h]
    add rsp, 460h
    popfq
    jmp qword ptr [ViceBoxOriginalPackClwb]
ViceBoxPackClwbTrampoline ENDP
END
