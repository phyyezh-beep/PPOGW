PPOGW

Overview:
This program is used to search gravitational wave signals using the PPO algorithm. For any program of calculating first-order phase 
transition gravitational waves, which can be treated as a black-box, PPO can significantly improve the efficiency of searching.

The physics solver module in the program is decoupled from this repository. To run this program (test_v1025 or test_v1102), an
update of 'import GI_lowT_0508 as GW' in 'test_v1025.py' and 'test_v1102.py' is necessary, which implements the following structure:

```python
class model:
    def __init__(self, g: float, v: float, lam: float, Xi: float ):
        """
        g   : float, Gauge coupling
        v   : float, Vacuum expectation value
        lam : float, Quartic scalar coupling
        Xi  : float, Gauge-fixing parameter
        """
        ......
    def GW_peak(self):
        ......
        """
        vw          : float, Bubble wall velocity 
        Tp          : float, Percolation temperature in GeV 
        Tc          : float, Critical temperature in GeV
        alpha_h     : float, Hidden/dark sector phase transition strength
        alpha_tot   : float, Total phase transition strength normalized to total radiation energy density
        BetaH       : float, Inverse phase transition duration normalized to Hubble rate (beta / H_*)
        kcol        : float, Bubble wall collision efficiency factor (kappa_col)
        ksw         : float, Plasma sound wave efficiency factor (kappa_sw)
        fpeak       : float, Peak frequency of the total GW spectrum in Hz 
        Omegahhpeak : float, Peak GW energy density Omega_GW h^2
        flag        : int,   Phase transition status flag (0: valid; -1: invalid), in general, this parameter can be fixed
                      to 0 in this function, because the invalid situation can be recognized via exception handling in
                      'test_v1025.py' and 'test_v1102.py'. 
        """
        return vw, Tp, Tc, alpha_h, alpha_tot, BetaH, kcol, ksw, fpeak, Omegahhpeak, flag
       
```

File Descriptions:

'test_v1025': Used to train the PPO agent from scratch, saving the model checkpoints and episode-by-episode search results. 
'test_v1102': Used to continue training PPO agent, which can transfer to another interval of vev, therefore, a result from 'test_v1025' is necessary.
'exbound': Provides the sensitivity curves of GW detectors (LISA and Taiji/TianQin), which are used to compute rewards depending on experimental-bound.
