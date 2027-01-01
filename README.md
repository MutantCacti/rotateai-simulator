# RotateAI Simulator

Tests ML inference binaries against real whale sensor data without embedded hardware. Measures file size, peak memory, instruction count, and FLOPs, then derives estimates of operating frequency, energy, duty cycle, and power consumption for a target MCU. Computes per-channel MAE and RMSE against ground truth.

Outputs a JSON report per deployment.

## Installation

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Requires `perf` (Linux) for instruction and FLOP counting.

## Usage

```sh
simulate --config CONFIG --binary BINARY --data DATA [--output OUTPUT]
```

| Flag | Description |
|------|-------------|
| `--config`, `-c` | Path to TOML config file |
| `--binary`, `-b` | Path to inference binary |
| `--data`, `-d` | Path to `.mat` file or directory of `.mat` files |
| `--output`, `-o` | Directory for reports (default: cwd) |

Example:

```sh
sim -c config/stm32u5.toml -b working/inference -d ~/data/mn11_157aprh.mat -o reports/
```

## Configuration

All hardware-specific constants are set in the config TOML. See `config/stm32u5.toml` for defaults.

| Key | Description | Unit |
|-----|-------------|------|
| `sample_rate` | Sensor sampling frequency | Hz |
| `voltage` | Supply voltage (VDD) | V |
| `DMIPS_per_MHz` | Dhrystone throughput | DMIPS/MHz |
| `uA_per_MHz` | Current draw per MHz | uA/MHz |
| `max_frequency` | Maximum operating frequency | MHz |
| `sleep_current_uA` | Sleep current | uA |
| `inputs` | Input channels, in order (required) | — |
| `cmdline` | Extra arguments passed to binary (optional) | — |

`inputs` names the channels the binary expects, from `ax ay az mx my mz p`,
and must match the `INPUT_CHANNELS` the binary was compiled with:

```toml
inputs = ["ax", "ay", "az", "p"]                    # 4 channels, A + p
inputs = ["ax", "ay", "az", "mx", "my", "mz", "p"]  # 7 channels, A + M + p
```

It has no default. A wrong width does not fail cleanly: the simulator either
hangs waiting on the binary or silently misreads every sample.

Only the `.mat` variables the listed channels need are required, so a 4-channel
binary is not blocked by a file without `M`.

`cmdline` is per-pipeline: arguments written for one binary will make another
exit non-zero. `config/stm32u5.toml` is for a 4-channel pipeline with no
arguments; `config/surface.toml` is the same board running a 7-channel pipeline
with a `cmdline`.

## Report Format

The simulator produces JSON file(s) containing:

- **benchmark** stats - file size, peak memory, instructions and FLOPs per
  *sample*, output count and ratio
- **derived** stats - minimum operating frequency, energy per sample, duty
  cycle, and power split into `active_power_mW`, `sleep_power_mW` and their
  total
- **error** stats - per-axis MAE and RMSE of the reconstructed `Aw` (g), or
  `null` when the binary emitted no corrections (a warning naming the file is
  printed to stderr; the run still succeeds)

See `docs/derivations.pdf` for how derived metrics are estimated.

Three notes on reading a report:

- **Per sample, not per inference.** `instructions_per_sample` is the total
  divided by the input length. It includes the stdio harness, which is a
  blocking read and a flush per sample here and would be a DMA transfer on a
  tag, so it is an upper bound.
- **Active and sleep power are separate** because the sleep floor is a property
  of the board, identical for every pipeline. At 10 uA and 1.2 V it is 12 uW,
  which is larger than a cheap pipeline's entire compute: quoting only the
  total makes two pipelines an order of magnitude apart look similar.
- **There is no PRH error.** A binary emits the *tag-on-animal* rotation, while
  a file's `pitch`/`roll`/`head` is the *animal's* attitude
  (`pitch == asin(Aw_x/|Aw|)` to 2e-16). The two were never comparable, so the
  old `MAE_PRH_rad`/`RMSE_PRH_rad` measured nothing and have been removed. The
  `Aw` error is the valid one.

## Binary Protocol

The inference binary communicates over stdin/stdout in lock-step. For each input sample:

- **Input**: one float32 per channel in `inputs`, in that order — 4 (`ax, ay, az, p`, 16 bytes) or 7 (`ax, ay, az, mx, my, mz, p`, 28 bytes)
- **Flag byte**: 1 byte — `0x01` if output follows, `0x00` if no output for this sample
- **Output** (only when flag is `0x01`): 3 float32s — `pitch, roll, heading` in radians (12 bytes)

The binary must write the flag byte after consuming each input sample, and flush stdout after each response. Binaries that produce output on every sample write `0x01` followed by 12 bytes each time.

## Testing

```sh
pip install -e ".[test]"
pytest
```
