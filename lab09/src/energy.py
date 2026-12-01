import logging
from time import perf_counter

import torch
from codecarbon import OfflineEmissionsTracker

from common import RESULTS, SEED, lab07, load_cnn, make_cnn, save_csv, setup

COUNTRY = 'POL'
EPOCHS = 5
LEARNING_RATE = 1e-3


def track(name, work):
    logging.getLogger('codecarbon').setLevel(logging.ERROR)
    tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY, save_to_file=False, log_level='error',
                                      measure_power_secs=1)
    tracker.start()
    start = perf_counter()
    count = work()
    seconds = perf_counter() - start
    tracker.stop()
    data = tracker.final_emissions_data
    joules = data.energy_consumed * 3.6e6
    return dict(run=name, items=count, wall_seconds=seconds, codecarbon_seconds=data.duration,
                energy_kwh=data.energy_consumed, energy_joules=joules, joules_per_item=joules / count,
                emissions_g_co2eq=data.emissions * 1000, emissions_mg_per_item=data.emissions * 1e6 / count,
                carbon_intensity_g_per_kwh=data.emissions * 1000 / data.energy_consumed,
                cpu_power_w=data.cpu_power, ram_power_w=data.ram_power, cpu_energy_kwh=data.cpu_energy,
                ram_energy_kwh=data.ram_energy, gpu_energy_kwh=data.gpu_energy,
                gpu_average_w=data.gpu_energy * 3.6e6 / data.duration,
                cpu_ram_joules=(data.cpu_energy + data.ram_energy) * 3.6e6,
                cpu_ram_joules_per_item=(data.cpu_energy + data.ram_energy) * 3.6e6 / count,
                country=COUNTRY, tracking_mode=data.tracking_mode, cpu_model=data.cpu_model,
                gpu_model=data.gpu_model)


def main():
    setup()
    common = lab07()
    train, _, test = common.load_data()
    torch.manual_seed(SEED)
    model = make_cnn()

    def training():
        common.train(model, train, EPOCHS, LEARNING_RATE, 'training_run')
        return EPOCHS * len(train)

    rows = [track('training_5_epochs', training)]
    rows[0]['test_accuracy'] = common.evaluate(model, common.eval_loader(test))[1]
    trained = load_cnn()
    images = [test[i][0].unsqueeze(0) for i in range(len(test))]

    @torch.inference_mode()
    def inference():
        for x in images:
            trained(x)
        return len(images)

    rows.append(track('inference_test_set_batch1', inference))
    rows[1]['test_accuracy'] = common.evaluate(trained, common.eval_loader(test))[1]
    rows[0]['inferences_with_same_energy'] = rows[0]['energy_joules'] / rows[1]['joules_per_item']
    rows[1]['inferences_with_same_energy'] = rows[1]['items']
    for row in rows:
        print(f"{row['run']}: {row['energy_joules']:.1f} J, {row['emissions_g_co2eq']:.4f} g CO2eq "
              f"in {row['wall_seconds']:.1f} s (estimate)", flush=True)
    save_csv(RESULTS / 'energy_carbon.csv', rows)


if __name__ == '__main__':
    main()
