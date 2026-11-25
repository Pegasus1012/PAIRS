import multiprocessing as mp
from register_extra import register
if __name__=='__main__':
 mp.set_start_method('spawn');register()
 from mani_skill.trajectory.replay_trajectory import main,parse_args
 main(parse_args())
