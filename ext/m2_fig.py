"""Redraw results_ext/fig_m2_pooled.png from results_ext/m2_pooled.json. usage: python -m ext.m2_fig"""
import json

from ext import m2

m2.figure(json.load(open("results_ext/m2_pooled.json")))
