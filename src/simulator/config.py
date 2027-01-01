'''
simulator/config.py
Parser for configuration of the microcontroller constants.

Created: 2026-02-21
 Author: Maxence Morel Dierckx
'''
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from pathlib import Path


# The input contract is per-binary. A pipeline's INPUT_CHANNELS (model_params.h)
# and the web UI's in_cols already vary; this is the key that lets a config say
# so. Names map to columns of the .mat variables in data.py.
VALID_INPUTS = ('ax', 'ay', 'az', 'mx', 'my', 'mz', 'p')

# There is deliberately no default. Sending the wrong width does not error: a
# binary expecting more floats blocks waiting for them, one expecting fewer
# reads the next sample's floats as this one's. Either way nothing says why.
MISSING_INPUTS = '''Missing variable inputs
  inputs is the binary's input contract and must match the INPUT_CHANNELS it
  was compiled with. It has no default, because a wrong width does not fail
  cleanly: the simulator hangs or silently misreads every sample. Add one of
    inputs = ["ax", "ay", "az", "p"]                    # 4 channels, A + p
    inputs = ["ax", "ay", "az", "mx", "my", "mz", "p"]  # 7 channels, A + M + p'''


class Config:
    '''A configuration object.'''

    def __init__(self, config_path_str: str) -> None:
        '''Load the configuration from the given path and validate it.'''
        config_path = Path(config_path_str)
        if not config_path.is_absolute():
            config_path = Path.cwd() / config_path_str
        try:
            with config_path.open('rb') as f:
                data = tomllib.load(f)
        except FileNotFoundError as e:
            print(f'Config file {config_path} not found.', file=sys.stderr)
            sys.exit(1)

        errors = self.validate(data)

        if not errors:
            values = self.extract_values(data)
            (self.sample_rate, self.voltage, self.DMIPS_per_MHz, self.uA_per_MHz, self.max_frequency, self.sleep_current_uA) = values
            self.cmdline = self.get_nested_value(data, 'cmdline')
            self.inputs = self.get_nested_value(data, 'inputs')

        else:
            errors_str = '\n'.join(errors)
            print(f'Config file {config_path} has errors:\n{errors_str}', file=sys.stderr)
            sys.exit(1)


    def validate(self, config: dict) -> list[str]:
        '''Validate that a given config contains the necessary keys with valid values.'''
        errors: list[str] = []

        for key in ['sample_rate', 'voltage', 'DMIPS_per_MHz', 'uA_per_MHz', 'max_frequency', 'sleep_current_uA']:

            value = self.get_nested_value(config, key)

            if value is None:
                errors.append(f'Missing variable {key}')

            else:
                try:
                    if value <= 0:
                        errors.append(f'{key} must be positive')

                except TypeError:
                    errors.append(f'{key} must be a number')

        inputs = self.get_nested_value(config, 'inputs')
        if inputs is None:
            errors.append(MISSING_INPUTS)
        elif not isinstance(inputs, list) or not inputs:
            errors.append('inputs must be a non-empty list of channel names')
        else:
            unknown = [c for c in inputs if c not in VALID_INPUTS]
            if unknown:
                errors.append(f'Unknown input channels {unknown}; '
                              f'valid names are {list(VALID_INPUTS)}')
            repeated = sorted({c for c in inputs if inputs.count(c) > 1})
            if repeated:
                errors.append(f'Repeated input channels {repeated}')

        return errors


    def extract_values(self, config: dict) -> tuple[float | int]:
        '''Extract the expected keys recursively'''
        values: list[float | int] = []

        for key in ['sample_rate', 'voltage', 'DMIPS_per_MHz', 'uA_per_MHz', 'max_frequency', 'sleep_current_uA']:
            values.append(self.get_nested_value(config, key))

        return tuple(values)


    def get_nested_value(self, d: dict, key: str):
        '''Extract the value of a key anywhere in a nested dict. Returns the first occurence.'''
        for k in d:
            if k == key:
                return d[k]
            elif isinstance(d[k], dict):
                result = self.get_nested_value(d[k], key)
                if result is not None:
                    return result


    def to_dict(self) -> dict[str, float | int]:
        '''Return the config values as a flat dict.'''
        d = {
            'sample_rate': self.sample_rate,
            'voltage': self.voltage,
            'DMIPS_per_MHz': self.DMIPS_per_MHz,
            'uA_per_MHz': self.uA_per_MHz,
            'max_frequency': self.max_frequency,
            'sleep_current_uA': self.sleep_current_uA,
        }
        if self.cmdline is not None:
            d['cmdline'] = self.cmdline
        d['inputs'] = self.inputs
        return d
