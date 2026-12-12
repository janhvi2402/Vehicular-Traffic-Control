import json, os
print(f"{'algo':8} seed net    wait    veh_wait queue  votes  forced  always_switch")
for a in ["dqn", "ppo", "ac", "ca", "gnn_ca"]:
    for n in ["4x4", "3x3"]:
        for s in range(3):
            p = f"runs/{a}_seed{s}/eval_{n}/summary.json"
            if not os.path.exists(p):
                print(f"{a:8} {s}    {n}   missing"); continue
            d = json.load(open(p)); r = d[a]
            g = lambda k: r.get(k, {}).get("mean", float("nan"))
            aw = d.get("always_switch", {}).get("mean_waiting_time", {}).get("mean", float("nan"))
            print(f"{a:8} {s}    {n}   {g('mean_waiting_time'):7.2f} {g('mean_vehicle_wait'):7.2f}  "
                  f"{g('mean_queue_length'):6.2f} {g('n_switch_votes'):6.0f} {g('n_forced_switches'):6.0f}  {aw:7.2f}")