'''
simulator/report.py
Calculate derived estimates, error, and save them with 
the benchmarking statistics as a JSON report.

Created: 2026-02-25
 Author: Maxence Morel Dierckx
'''
import sys
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp

from simulator.config import Config
from simulator.runner import SimResult


def r(value, sigfigs=3):
    '''Round a value or numpy array to a given number of significant figures.'''
    if isinstance(value, np.ndarray):
        return [r(v, sigfigs) for v in value]
    value = float(value)
    if value == 0:
        return 0.0
    digits = -int(np.floor(np.log10(abs(value)))) + (sigfigs - 1)
    return round(value, digits)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def save_report(binary: str, config: Config, data: dict[str, np.ndarray], result: SimResult, output_path: Path) -> None:
    '''Calculate derived estimates, error, and save them with
    the benchmarking statistics as a JSON report.'''
    (minimum_frequency,
     energy_per_sample,
     duty_cycle,
     active_power,
     sleep_power) = derive_metrics(config, result)

    errors = calculate_errors(data, result)

    data_file = data['_source']
    batch_name = data_file.removesuffix('.mat').replace('_', '-')
    suffix = format(hash(result) % 0xFFFF, '04x')
    name = f'simreport_{binary}_{batch_name}_{suffix}'

    report = {
        'name': name,
        'binary': binary,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'data_file': data_file,
        'config': config.to_dict(),
        'benchmark': {
            'file_size_KiB': r(result.benchmark.file_size / 1024),
            'memory_usage_KiB': r(result.arena_used_bytes / 1024) if result.arena_used_bytes else None,
            # Per SAMPLE, not per inference: result.N is the input length. The
            # old key said inference and was read as such. Includes the stdio
            # harness (one read, one write and a flush per sample), which on a
            # tag would be a DMA transfer instead.
            'instructions_per_sample': int(result.benchmark.total_instructions / result.N),
            'FLOPS_per_sample': int(result.benchmark.total_flops / result.N),
            'simulation_time_s': r(result.benchmark.cpu_time),
            'cpu_time_s': r(result.benchmark.cpu_time),
            'wall_time_s': r(result.wall_time),
            'output_count': result.output_count,
            'output_ratio': r(result.output_ratio),
        },
        'derived': {
            'minimum_operating_frequency_MHz': r(minimum_frequency),
            'energy_per_sample_mJ': r(energy_per_sample),
            'duty_cycle': r(duty_cycle),
            # Split, because for a cheap pipeline the total is almost entirely
            # the sleep floor and quoting only the total hides the difference
            # between pipelines. At 10 uA and 1.2 V the floor is 12 uW, which
            # is ~75x prhpredict's compute and ~0.05x `full`'s.
            'active_power_mW': r(active_power),
            'sleep_power_mW': r(sleep_power),
            'power_consumption_mW': r(active_power + sleep_power),
        },
        # No PRH error. The binary emits the TAG-ON-ANIMAL rotation; the file's
        # pitch/roll/head is the ANIMAL's attitude (pitch == asin(Aw_x/|Aw|) to
        # 2e-16). They are different quantities, so the old MAE_PRH_rad /
        # RMSE_PRH_rad compared nothing and are gone. Aw is the valid check.
        'error': {
            'MAE_Aw_g': r(errors['mae_aw']),
            'RMSE_Aw_g': r(errors['rmse_aw']),
        } if errors else None
    }
    with open(output_path / f'{name}.json', 'w') as f:
        json.dump(report, f, indent=4, cls=NumpyEncoder)


def derive_metrics(config: Config, result: SimResult) -> tuple[float]:
    '''Return the estimated values derived as shown in docs/derivations.pdf.

    Active and sleep power are returned separately. They answer different
    questions: active power is what the pipeline costs and is the only part
    that distinguishes one from another, while the sleep floor is a property
    of the board and is paid identically by all of them.
    '''

    instructions_per_sample = result.benchmark.total_instructions / result.N

    # Minimum operating frequency (MHz) for duty cycle = 1
    minimum_frequency = (instructions_per_sample * config.sample_rate) / (config.DMIPS_per_MHz * 1e6)

    # Energy per sample (mJ) — frequency-independent within a voltage range
    charge_per_sample = config.uA_per_MHz * instructions_per_sample / (config.DMIPS_per_MHz * 1e6)
    energy_per_sample = config.voltage * charge_per_sample / 1e3

    # Duty cycle at maximum operating frequency
    duty_cycle = minimum_frequency / config.max_frequency

    active_power = energy_per_sample * config.sample_rate
    sleep_power = config.voltage * config.sleep_current_uA * 1e-3 * (1 - duty_cycle)

    return (minimum_frequency, energy_per_sample, duty_cycle,
            active_power, sleep_power)


def calculate_errors(data: dict[str, np.ndarray], result: SimResult) -> dict[str, np.ndarray] | None:
    '''Per-axis MAE and RMSE of the reconstructed Aw over all input samples.

    The sparse corrections are SLERPed to full length. Interpolating the three
    angles independently, as this used to, takes the long way round the circle:
    on gm19_257a a heading step from 49 deg to -173 deg swept 222 deg through
    zero instead of the 138 deg it should. Slerp is also what server.interpolate
    and breath_test/compare.py do, so the three agree.

    Returns None when the binary emitted nothing: there is no correction to
    score, and an all-identity reconstruction would be reported as if it were
    the pipeline's answer.
    '''
    if result.output_count == 0:
        return None

    N = len(data['Aw'])
    rots = Rotation.from_euler('ZYX', np.column_stack(
        [result.prh[:, 2], -result.prh[:, 0], result.prh[:, 1]]))
    x_out = np.asarray(result.output_indices, dtype=float)
    x_all = np.arange(N, dtype=float)

    if len(x_out) == 1:
        interp = rots[np.zeros(N, dtype=int)]
    else:
        # Held constant outside the emitted range, as the web UI does.
        interp = Slerp(x_out, rots)(np.clip(x_all, x_out[0], x_out[-1]))

    predicted_Aw = interp.apply(data['A'].astype('float'))
    aw_diff = data['Aw'].astype('float') - predicted_Aw

    return {
        'mae_aw': np.mean(np.abs(aw_diff), axis=0),
        'rmse_aw': np.sqrt(np.mean(aw_diff ** 2, axis=0)),
    }

