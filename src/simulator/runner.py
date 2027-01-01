'''
simulator/runner.py
Orchestrator for the simulation layer logic.

Created: 2026-02-24
 Author: Maxence Morel Dierckx
'''
import sys
import struct
import subprocess
import tempfile
import time
import numpy as np
from pathlib import Path

from simulator.bench import Benchmarker
from simulator.data import CHANNEL_SOURCE


class SimResult:
    '''An object holding all the measured results of the simulation'''

    def __init__(self, N: int) -> None:
        self.N = N
        self.prh: np.ndarray = np.zeros((N, 3))
        self.sample_index = 0
        self.output_indices: list[int] = []
        self.benchmark = None
        self.wall_time = None
        self.arena_used_bytes = None


    def add_row(self, sample: list[float], input_index: int) -> None:
        '''Add a corrected sample. Format: p r h.'''
        self.prh[self.sample_index] = sample
        self.output_indices.append(input_index)
        self.sample_index += 1


    def trim(self) -> None:
        '''Trim pre-allocated arrays to actual output count.'''
        n = self.sample_index
        self.prh = self.prh[:n]


    @property
    def output_count(self) -> int:
        return self.sample_index

    @property
    def output_ratio(self) -> float:
        return self.sample_index / self.N if self.N > 0 else 0.0


class Simulator:
    '''The executor of single simulations.'''

    def __init__(self, binary_path_str: str, cmdline: str = None, *,
                 inputs: list[str]) -> None:
        '''Load and validate the binary file.

        `inputs` is the binary's input contract, from the config. It used to be
        hard-coded to ax/ay/az/p, which meant the 7-channel model pipelines
        (TASK_NOT_spermwhale, built as `surface`) could not run here at all.
        It is required, with no fallback: see config.MISSING_INPUTS.
        '''
        binary_path = Path(binary_path_str)
        if not binary_path.is_absolute():
            binary_path = Path.cwd() / binary_path_str

        if binary_path.is_file():
            self.binary = binary_path

        else:
            print(f'Binary path {binary_path} not found.', file=sys.stderr)
            sys.exit(1)

        self.cmdline = cmdline
        self.inputs = list(inputs)


    @staticmethod
    def _cleanup(process, stderr_file):
        '''Close all process pipes and the stderr file to prevent finalizer errors.'''
        for pipe in (process.stdin, process.stdout, stderr_file):
            try:
                pipe.close()
            except Exception:
                pass


    @staticmethod
    def _read_stderr(stderr_file) -> str:
        '''Return everything the binary wrote to stderr. Call after it exits.'''
        stderr_file.seek(0)
        return stderr_file.read().decode(errors='replace').strip()


    def run(self, data: dict[str, np.ndarray], progress=None) -> SimResult:
        '''Run the binary on the given data and return the simulation result.
        progress: optional callable(iterable, total=int) -> iterable (for tqdm).'''
        A = data['A']
        steps = len(A) # Data lengths all the same (from data.py)
        result = SimResult(steps)

        # Assemble the input matrix once, in the order the binary expects, so
        # the per-sample path is a slice and a pack rather than an index chase.
        columns = []
        for name in self.inputs:
            var, col = CHANNEL_SOURCE[name]
            series = data[var]
            columns.append(series if col is None else series[:, col])
        inputs = np.column_stack(columns).astype(np.float32)
        fmt = f'{len(self.inputs)}f'

        # Open the binary process
        cmd = [str(self.binary)]
        if self.cmdline:
            cmd.extend(self.cmdline.split())

        # stderr goes to a file, not a pipe. Nothing reads it until the binary
        # exits, so a pipe would fill at 64 KiB and block the binary mid-write
        # while this loop blocks waiting for its flag byte: a deadlock. A file
        # has no such limit and needs no reader thread.
        stderr_file = tempfile.TemporaryFile()
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
        )

        # Pass it to the benchmarker
        benchmarker = Benchmarker(self.binary, process)
        result.benchmark = benchmarker

        # Run the main simulation loop
        t0 = time.monotonic()
        loop = range(steps)
        if progress:
            loop = progress(loop, total=steps)
        for i in loop:

            # Input contract: whatever config.inputs lists, in that order.
            sample = struct.pack(fmt, *inputs[i])

            try:
                process.stdin.write(sample)
                process.stdin.flush()
            except BrokenPipeError:
                process.wait()
                stderr = self._read_stderr(stderr_file)
                msg = f'Binary exited with code {process.returncode}'
                if stderr:
                    msg += f': {stderr}'
                self._cleanup(process, stderr_file)
                print(msg, file=sys.stderr)
                sys.exit(1)

            # Read flag byte
            flag = process.stdout.read(1)
            if len(flag) != 1:
                process.wait()
                stderr = self._read_stderr(stderr_file)
                msg = f'Binary returned {len(flag)} bytes for flag, expected 1'
                if stderr:
                    msg += f': {stderr}'
                self._cleanup(process, stderr_file)
                print(msg, file=sys.stderr)
                sys.exit(1)

            if flag == b'\x01':
                # Output follows: 3 float32s = 12 bytes (pitch, roll, heading in radians)
                output = process.stdout.read(12)
                if len(output) != 12:
                    self._cleanup(process, stderr_file)
                    print(f'Binary returned {len(output)} bytes, expected 12.', file=sys.stderr)
                    sys.exit(1)

                try:
                    corrected_sample = struct.unpack('3f', output)
                except struct.error as e:
                    self._cleanup(process, stderr_file)
                    print(f'Parsing binary output failed: {e}', file=sys.stderr)
                    sys.exit(1)

                result.add_row(corrected_sample, i)

            elif flag != b'\x00':
                self._cleanup(process, stderr_file)
                print(f'Binary returned invalid flag byte: {flag!r}', file=sys.stderr)
                sys.exit(1)

        result.wall_time = time.monotonic() - t0
        result.trim()
        process.stdin.close()
        remaining = process.stdout.read()
        if remaining:
            print(f'Warning: binary wrote {len(remaining)} extra bytes after expected output.')
        process.wait()
        stderr = self._read_stderr(stderr_file)
        if process.returncode != 0:
            msg = f'Binary exited with code {process.returncode}'
            if stderr:
                msg += f': {stderr}'
            self._cleanup(process, stderr_file)
            print(msg, file=sys.stderr)
            sys.exit(1)

        # Parse arena_used_bytes from binary stderr
        for line in stderr.splitlines():
            if line.startswith('arena_used_bytes:'):
                result.arena_used_bytes = int(line.split(':')[1])
                break

        self._cleanup(process, stderr_file)
        benchmarker.collect()

        return result
