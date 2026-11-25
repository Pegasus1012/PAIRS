"""Isolated official task registration for local ManiSkill missing StackPyramid."""
import importlib.util,sys
from common import ROOT

def register():
 import gymnasium as gym
 import mani_skill.envs
 if 'StackPyramid-v1' not in gym.registry:
  spec=importlib.util.spec_from_file_location('doppler_official_stack_pyramid',ROOT/'vendor/stack_pyramid.py')
  m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
