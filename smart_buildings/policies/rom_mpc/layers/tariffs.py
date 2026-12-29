"""Reward weights per step and per watt, from the published reward function (EnergyCarbonRegret):
0.2 * (cost + carbon) / (their maxima at 80 kW electricity + 205 kW gas per air handler)."""
import numpy as np
CARBON=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])/1e6
WEEKDAY=np.array([16.]*6+[18.]*6+[20.]*7+[16.]*5)/1e5; WEEKEND=16e-5
GAS_PRICE=7.65   # yearly mean of the published monthly prices; the month is not observed
GAS_CARBON=53.12/293.07107/1000.
def weights(hour,work,n_ahu,gas_price=GAS_PRICE):
    """returns loss per watt of electricity and of gas"""
    h=hour.astype(int); pe=np.where(work,WEEKDAY[h],WEEKEND); pg=gas_price/293.07107/1000.; K=n_ahu
    f=.2/(pe*80e3*K+pg*205e3*K); g=.2/(CARBON[h]*80e3*K+GAS_CARBON*205e3*K)
    return f*pe+g*CARBON[h], f*pg+g*GAS_CARBON
