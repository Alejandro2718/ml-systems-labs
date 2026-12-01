import json
import platform
import subprocess

import psutil
import torch

from common import LOAD_LIMIT, RESULTS, THREADS, save_csv, setup

QUERY = ("$c = Get-CimInstance Win32_Processor; $b = Get-CimInstance Win32_Battery; "
         "$m = Get-CimInstance Win32_PhysicalMemory; "
         "[pscustomobject]@{cpu=$c.Name.Trim(); cores=$c.NumberOfCores; logical=$c.NumberOfLogicalProcessors; "
         "base_mhz=$c.MaxClockSpeed; l2_kb=$c.L2CacheSize; l3_kb=$c.L3CacheSize; "
         "battery_status=$b.BatteryStatus; battery_percent=$b.EstimatedChargeRemaining; "
         "memory_modules=@($m).Count; memory_gb=[math]::Round(($m | Measure-Object Capacity -Sum).Sum / 1GB); "
         "memory_mts=($m | Select-Object -First 1).ConfiguredClockSpeed} | ConvertTo-Json")


def power_plan():
    text = subprocess.run(['powercfg', '/getactivescheme'], capture_output=True, text=True).stdout
    return text.split('(')[-1].split(')')[0].strip() if '(' in text else text.strip()


def collect():
    info = json.loads(subprocess.run(['powershell', '-NoProfile', '-Command', QUERY],
                                     capture_output=True, text=True).stdout)
    load = psutil.cpu_percent(interval=5)
    return dict(info, power_source='AC' if info['battery_status'] == 2 else 'battery', power_plan=power_plan(),
                background_cpu_percent_5s=load, background_load_ok=load <= LOAD_LIMIT,
                processes=len(psutil.pids()), os=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, torch_threads=THREADS, torch_parallel=torch.__config__.parallel_info()
                .splitlines()[3].strip(), mkldnn=torch.backends.mkldnn.is_available())


def main():
    setup()
    values = collect()
    save_csv(RESULTS / 'environment.csv', [dict(setting=k, value=v) for k, v in values.items()])
    for key, value in values.items():
        print(f'{key}: {value}', flush=True)
    if values['power_source'] != 'AC' or not values['background_load_ok']:
        print('DEVIATION: the controlled conditions in protocol.md are not met', flush=True)
    return values


if __name__ == '__main__':
    main()
