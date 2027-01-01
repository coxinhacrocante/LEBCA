# Ambiente e Hardware — Servidor antiX (`antix1`) + Estação Windows

Documento de referência técnica gerado após inspeção direta via SSH/WinFsp-SSHFS em **01/01/2027**.

---

## 1. Visão Geral e Topologia

| Lado | Sistema | Caminho do Projeto | Papel |
| :--- | :--- | :--- | :--- |
| **Estação Local (Windows)** | Windows 11 Home 64-bit (Build 26300) | `Z:\PrimeiroProjeto` | Edição/acesso aos arquivos via **WinFsp / FUSE-SSHFS** (`\\sshfs\lucas@192.168.1.116\Documents`) |
| **Servidor Linux (`antix1`)** | antiX-26 x64-full (Debian 13.4 Trixie nosystemd) | `/home/lucas/Documents/PrimeiroProjeto` | Execução nativa Linux, compilação e ambiente Python (`.venv`) |

- **Latência de rede local (`192.168.1.116`):** `1–3 ms` (ping ICMP).
- **Resumo da estação Windows local:** CPU Intel 8 cores / 16 threads (`@ 2.60 GHz`, max `3110 MHz`), ~23,8 GiB RAM (`24.931.776 KB`), GPUs Intel UHD Graphics + AMD Radeon RX 580 2048SP, Python `3.15.2`, Git e OpenSSH `9.5p2` instalados.

---

## 2. Hardware Completo do Servidor (`antix1`)

### Máquina, Placa-Mãe e BIOS
- **Fabricante / Modelo:** `Dell Inc.` `Vostro1510` (notebook, chassis type `8` — Portable)
- **Placa-mãe:** `Dell Inc.` `0M277C`
- **BIOS:** `Dell Inc.` versão `A10` (`07/10/2008`)

### Processador (CPU)
- **Modelo:** `Intel(R) Core(TM)2 Duo CPU T7250 @ 2.00GHz` (arquitetura `Core2 Merom`, `x86_64`)
- **Núcleos / Threads:** 2 cores físicos, 2 threads (`1` thread/core, `1` socket)
- **Frequência e Governador:** `800 MHz` – `2001 MHz` (`acpi-cpufreq` com governador `schedutil`; disponíveis: `performance`, `schedutil`)
- **Cache:** L1d `64 KiB` (2 instâncias), L1i `64 KiB` (2 instâncias), L2 `2 MiB` (1 instância)
- **Virtualização:** `VT-x` (`vmx`) habilitado
- **Endereçamento:** `36 bits` físico, `48 bits` virtual (`3990.14` BogoMIPS por core)
- **Flags / Limitações importantes de ISA:**
  - Suporta: `mmx`, `sse`, `sse2`, `pni` (SSE3), `ssse3`, `lm` (64-bit), `nx`, `pae`, `cx16`, `vmx`.
  - **NÃO possui:** `SSE4.1`, `SSE4.2`, `AVX`, `AVX2` nem `AES-NI`.
  - **Impacto prático:** Binários pré-compilados modernos (ex.: wheels de PyTorch, TensorFlow, Polars ou crates Rust compilados com `target-cpu` mais novo) podem falhar com `Illegal instruction` (`SIGILL`) se exigirem `SSE4.2` ou `AVX`.

### Memória RAM e Swap
- **Capacidade instalada:** `3 GB` DDR2 `667 MT/s` (`2,9 GiB` utilizáveis pelo kernel; ~`482–499 MiB` em uso em idle, ~`2,4 GiB` disponíveis)
- **Slots (`dmidecode`):**
  - `JDIM1`: `2 GB` DDR2 `667 MT/s` (fabricante `7F98...`)
  - `JDIM2`: `1 GB` DDR2 `667 MT/s` (Hynix `HYMP512S64CP8-Y5`)
- **Capacidade máxima da placa:** `4 GB` (2 slots; máximo `2×2 GB`)
- **Swap:** Arquivo `/swap/swap` de `5,91 GiB` (`6.193.148 KiB`), prioridade `-2`, uso `0 B` em idle

### Armazenamento e Saúde SMART
- **Disco (`/dev/sda`):** HDD mecânico 2.5" SATA II **FUJITSU MHZ2160BH G2** (`160 GB` / `149,05 GiB`, rotacional `1`, `512 B` lógico/físico, escalonador `mq-deadline`)
- **Particionamento e FS:** Partição única `/dev/sda1` (`ext4`, montada em `/` com `noatime`) — `146G` total, `18G` usados (`13%`), `122G` livres
- **Saúde SMART (`smartctl 7.4`):**
  - Resultado geral: **`PASSED`**
  - `Reallocated_Sector_Ct`: `0` (limite `024`)
  - `Temperature_Celsius`: `43 °C` (Mín `18 °C` / Máx `60 °C`)
  - `Power_Cycle_Count`: `6.566` | `Load_Cycle_Count`: `110.895`
  - `Power_On_Hours`: `VALUE=65` (raw `1053097`, contador específico da fabricante)
  - **Atenção:** Trata-se de um HDD mecânico da geração ~2008; manter backups externos frequentes de código e dados importantes.

### Chipset, Vídeo, Rede e Periféricos
- **Chipset:** Intel Mobile `PM965/GM965/GL960` + Southbridge `ICH8M` (SATA AHCI `8086:2829`, 5× UHCI USB 1.1 + 2× EHCI USB 2.0, HD Audio `8086:284b`, SMBus)
- **GPU:** Intel Mobile `GM965/GL960` integrada (`i915` / Mesa `25.0.7-2` `crocus`, tela `1280x800`)
- **Rede Cabeada (`eth0`):** Realtek `RTL8111/8168/8211/8411` (`r8169`) — **`UP`, `1000 Mbps` full duplex**, IP `192.168.1.116/24` + IPv6 ativo
- **Rede Wi-Fi (`wlan0`):** Broadcom `BCM4312` 802.11b/g LP-PHY (`wl`) — estado `DORMANT` (inativa)
- **Outros controladores / USB:** O2 Micro FireWire IEEE 1394 + leitor SD/MMC/MS/xD, webcam integrada Microdia Sonix (`0c45:63e0`), teclado e mouse óptico USB conectados

### Térmica e Energia
- **Temperatura da CPU (`coretemp`):** `52–56 °C` em uso leve (`crit = +100.0 °C`)
- **Ventoinha (`dell_smm`):** reportou `5500 RPM` / `0 RPM` conforme carga
- **Alimentação:** Fonte AC (`ACAD`) conectada (`online=1`)
- **Bateria (`BAT1`):** `Not charging`, `0 Wh` de carga, saúde residual **`3,4 / 57,7 Wh` (`6%`)** — **não segura carga em queda de energia** (não funciona como nobreak).

---

## 3. Sistema Operacional, Serviços e Toolchain

- **Distribuição:** `antiX-26_x64-full` (*Stephen Kapos*, 21/03/2026) baseada em **Debian GNU/Linux 13.4 (trixie) nosystemd**
- **Kernel:** `6.6.119-antix.1-amd64-smp` (`PREEMPT_DYNAMIC`, `x86_64`)
- **Init System:** **`runit`** (PID 1 — sem `systemd`)
- **Locale / Timezone:** `en_US.UTF-8` / `Etc/GMT+3`
- **Serviços e processos ativos relevantes:** `sshd` (OpenSSH `10.3p1`), `Xorg` + `slimski` + `icewm` + `zzzfm` + `conky` + `pipewire`/`wireplumber`, `connman`, `dhcpcd`, `cron`/`anacron`, `smartmontools`, e agente `.vscode-server`.
- **Ferramentas de desenvolvimento no servidor:**
  - `python3` / `python`: `Python 3.13.5` (`/usr/bin/python3`)
  - `pip3` (`python3-pip` `25.1.1+dfsg-1`) e `python3-venv` (`3.13.5-1`) instalados via `apt`
  - `gcc` / `g++`: `14.2.0` (`Debian 14.2.0-19`)
  - `make`: `GNU Make 4.4.1`
  - `git`: `2.47.3`
  - `node`: `v20.20.2` / `npm`: `10.8.2`
  - `curl` `8.14.1` (OpenSSL `3.5.5`), `wget` `1.25.0`, `tmux`, `htop` `3.4.1`
  - Não instalados: `uv`, `cmake`, `sqlite3` CLI, `screen`

---

## 4. Resultados dos Testes do Ambiente

1. **Sincronização Windows (`Z:\`) ↔ Servidor (`~/Documents`) via SSHFS:**
   - Criação de arquivo de teste de `918.528 bytes` (`~897 KiB`) pelo Windows levou `445 ms`.
   - Visível imediatamente no servidor como `-rwx------ 1 lucas lucas 918528` e removido com sucesso.
2. **Teste de I/O em `/tmp` (`tmpfs` em RAM):**
   - Escrita sequencial (`16 MiB` com `fdatasync` em `/tmp`, montado em `tmpfs`): `513 MB/s` (`0,0327 s`).
   - Leitura sequencial (`16 MiB` de `/tmp`): `818 MB/s` (`0,0205 s`).
3. **Conectividade Internet / PyPI:**
   - `curl -Is https://pypi.org/simple/` retornou **`HTTP/2 200`** com sucesso.

---

## 5. Ambiente Virtual Python (`.venv`) em `PrimeiroProjeto`

- **Caminho no servidor Linux:** `/home/lucas/Documents/PrimeiroProjeto/.venv`
- **Caminho visto no Windows (SSHFS):** `Z:\PrimeiroProjeto\.venv`
- **Versões verificadas no servidor:**
  - Python: `Python 3.13.5` (`sys.prefix == /home/lucas/Documents/PrimeiroProjeto/.venv`, `in_venv: True`)
  - `pip`: `25.1.1`
  - OpenSSL: `OpenSSL 3.5.5 27 Jan 2026`
  - SQLite (módulo `sqlite3` embutido): `3.46.1`

### Como usar corretamente
- **Ativar e rodar sempre no servidor Linux (via SSH/terminal local do antiX):**
  ```bash
  cd ~/Documents/PrimeiroProjeto
  source .venv/bin/activate
  python --version
  ```
- Ou executar diretamente sem ativar:
  ```bash
  ~/Documents/PrimeiroProjeto/.venv/bin/python seu_script.py
  ~/Documents/PrimeiroProjeto/.venv/bin/pip install <pacote>
  ```
- **Atenção:** Os binários em `.venv/bin/` são ELF 64-bit para Linux. **Não** tente executá-los no Windows nem recrie a `.venv` usando o Python `3.15.2` do Windows.

---

## 6. Boas Práticas e Cuidados neste Servidor

- **CPU sem SSE4.2 / AVX:** Prefira pacotes Python puros ou wheels compatíveis com `x86_64` genérico; se algum pacote exigir compilação local, já há `gcc 14.2` e `make` disponíveis (pode ser necessário instalar `python3-dev` se compilar extensões C).
- **RAM limitada (3 GB):** Evite `make -j` irrestrito em compilações pesadas e use `pip install --no-cache-dir` ao instalar pacotes grandes para economizar RAM/disco.
- **HDD antigo + Bateria esgotada (6%):** Como o notebook não segura carga sem energia da tomada e o HDD é de ~2008, mantenha código versionado em Git remoto/outra máquina.
- **Fluxo recomendado:** Edite arquivos confortavelmente pelo Windows em `Z:\PrimeiroProjeto` (ou VS Code Remote SSH) e execute/instale dependências sempre no Linux via SSH.
- **Nota prática de ISA no `antix1` (Core 2 Duo sem SSE4.1/AVX):** wheels modernos do PyPI como `numpy 2.6.0` disparam `Illegal instruction (SIGILL)`. A solução aplicada na `.venv` foi instalar os pacotes baseline `x86-64` do Debian 13 (`python3-numpy`, `python3-matplotlib` e `python3-onnxruntime 1.21.0`) via `apt` e habilitar `include-system-site-packages = true` em `.venv/pyvenv.cfg`.
