python average_timing_benchmark.py 
python average_timing_benchmark.py 
python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.DefaultAgents.NaiveAgent NaiveAgent"
grep -n "HEX_TIMING_FILE" agents/Group004/agent.py
grep -nE "timing|perf_counter|inference_time|inference_calls" agents/Group004/mcts_new.py
python -m py_compile agents/Group004/agent.py agents/Group004/mcts_new.py
python average_timing_benchmark.py 
python Hex.py --help
python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.DefaultAgents.agent HexZeroAgent"
ls
cd agents/Group004/
ls
python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.Group004.agent HexZeroAgent"
cd ../
cd ../
python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.Group004.agent HexZeroAgent"
python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.Group004.agent HexZeroAgent"
ls
git status
clear
ls
python3 check_submission.py 
python3 check_submission.py Group004
git pull
python3 check_submission.py Group004
exit
