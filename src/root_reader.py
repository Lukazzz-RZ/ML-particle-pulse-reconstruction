"""Read and plot a selected Micromegas ROOT event.

The input tree must contain timestamp, signal_ids and signal_values branches.
Each channel contains 512 consecutive samples by default.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import uproot

def decode_channels(signal_ids, signal_values, samples=512):
    ids = np.asarray(signal_ids)
    raw = np.asarray(signal_values)
    if samples <= 0 or raw.size != len(ids)*samples:
        raise ValueError("Sample count does not match the channel layout")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Channel identifiers must be unique within an event")
    values = raw.astype(np.uint16).astype(np.int16).reshape(len(ids), samples)
    return {int(key): row for key, row in zip(ids, values)}

def read_event(path, event, tree_name="events", samples=512):
    with uproot.open(path) as file:
        tree = file[tree_name]
        if not 0 <= event < tree.num_entries:
            raise IndexError(f"Event index must lie in [0, {tree.num_entries})")
        arrays = tree.arrays(["timestamp", "signal_ids", "signal_values"],
                             entry_start=event, entry_stop=event+1, library="ak")
        return arrays["timestamp"][0], decode_channels(
            arrays["signal_ids"][0], arrays["signal_values"][0], samples)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--event", type=int, default=0)
    parser.add_argument("--tree", default="events")
    parser.add_argument("--samples-per-channel", type=int, default=512)
    parser.add_argument("--output", type=Path, help="Save plot instead of displaying it")
    args = parser.parse_args()
    timestamp, channels = read_event(args.file, args.event, args.tree, args.samples_per_channel)
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    for channel, values in channels.items():
        ax.plot(values, label=f"Channel {channel}")
    ax.set(title=f"Detector waveform · event {args.event}", xlabel="Sample index", ylabel="ADC amplitude")
    ax.grid(alpha=0.25)
    if channels:
        ax.legend()
    print(f"Timestamp: {timestamp}; channels: {len(channels)}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=180)
        plt.close(fig)
    else:
        plt.show()

if __name__ == "__main__":
    main()
