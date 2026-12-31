import numpy as np

fields = ["Type", "Air temperature [K]", "Process temperature [K]",
          "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

def features(data, extra):
    out = data[fields].copy()
    if extra:
        _, air, process, rpm, torque, wear = fields
        out["delta_K"] = out[process] - out[air]
        out["power_W"] = out[torque] * out[rpm] * (2 * np.pi / 60)
        out["load"] = out[wear] * out[torque]
    return out
