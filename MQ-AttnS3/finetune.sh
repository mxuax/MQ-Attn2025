#python run_experiment.py --data_name LastFM
#python run_experiment.py --data_name Beauty
#python run_experiment.py --data_name Toys_and_Games
#python run_experiment.py --data_name Sports_and_Outdoors

python run_experiment.py --data_name LastFM --hidden_size=128 --attention_probs_dropout_prob=0.3 --hidden_dropout_prob=0.5 --num_queries=5 --lr=0.0005

#python run_experiment.py --data_name LastFM --hidden_size=64 --attention_probs_dropout_prob=0.5 --hidden_dropout_prob=0.5 --lr=0.001