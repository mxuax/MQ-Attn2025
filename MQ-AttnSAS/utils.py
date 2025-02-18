import sys
import copy
import torch
import random
import pickle
import numpy as np

from collections import defaultdict
from multiprocessing import Process, Queue
from uncertainty import *



def build_index(dataset_name):

    ui_mat = np.loadtxt('data/%s.txt' % dataset_name, dtype=np.int32)

    n_users = ui_mat[:, 0].max()
    n_items = ui_mat[:, 1].max()

    u2i_index = [[] for _ in range(n_users + 1)]
    i2u_index = [[] for _ in range(n_items + 1)]

    for ui_pair in ui_mat:
        u2i_index[ui_pair[0]].append(ui_pair[1])
        i2u_index[ui_pair[1]].append(ui_pair[0])

    return u2i_index, i2u_index

# sampler for batch generation
def random_neq(draw_type, l, r, s):
    if draw_type:
        t = np.random.randint(l, r)
        while t in s:
            t = np.random.randint(l, r)
    else:
        t = np.random.choice(id_array, size=1, p=prob_array)[0]
        while t in s:
            t = np.random.choice(id_array, size=1, p=prob_array)[0]
    return t


def generate_truncated_datasets(user_train, num_datasets=5, truncation_percent=0.2, seed=42):
    """
    Generate multiple training datasets with truncated sequences.

    Args:
        user_train (dict): Original training data (user -> sequence).
        num_datasets (int): Number of truncated datasets to generate.
        truncation_percent (float): Percentage of users to truncate.
        seed (int): Random seed for reproducibility.

    Returns:
        list: A list of truncated training datasets and their sampled user IDs.
    """
    np.random.seed(seed)
    user_ids = [u for u in user_train if len(user_train[u]) > 1]  # Only users eligible for truncation
    total_users = len(user_ids)
    num_users_to_truncate = int(truncation_percent * total_users)

    if num_users_to_truncate == 0:
        raise ValueError("Truncation percentage is too small or not enough users with sequences > 1.")

    truncated_datasets = []
    sampled_user_lists = []

    for _ in range(num_datasets):
        truncated_user_train = copy.deepcopy(user_train)

        # Randomly select users to truncate
        truncated_users = np.random.choice(user_ids, size=num_users_to_truncate, replace=False)
        sampled_user_lists.append(truncated_users)

        # Perform truncation
        for user in truncated_users:
            truncated_user_train[user] = truncated_user_train[user][:-1]  # Remove the last item

        truncated_datasets.append(truncated_user_train)

    return truncated_datasets, sampled_user_lists


def sample_function(user_train, usernum, itemnum, batch_size, maxlen, result_queue, SEED, draw_type):
    def sample(draw_type, uid):

        # uid = np.random.randint(1, usernum + 1)
        while len(user_train[uid]) <= 1: uid = np.random.randint(1, usernum + 1)

        seq = np.zeros([maxlen], dtype=np.int32)
        pos = np.zeros([maxlen], dtype=np.int32)
        neg = np.zeros([maxlen], dtype=np.int32)
        nxt = user_train[uid][-1]
        idx = maxlen - 1

        ts = set(user_train[uid])
        for i in reversed(user_train[uid][:-1]):
            seq[idx] = i
            pos[idx] = nxt
            if nxt != 0: neg[idx] = random_neq(draw_type, 1, itemnum + 1, ts)
            nxt = i
            idx -= 1
            if idx == -1: break

        return (uid, seq, pos, neg)

    np.random.seed(SEED)
    uids = np.arange(1, usernum+1, dtype=np.int32)
    counter = 0
    while True:
        if counter % usernum == 0:
            np.random.shuffle(uids)
        one_batch = []
        for i in range(batch_size):
            one_batch.append(sample(draw_type, uids[counter % usernum]))
            counter += 1
        result_queue.put(zip(*one_batch))


class WarpSampler(object):
    def __init__(self, User, usernum, itemnum, batch_size=64, maxlen=10, n_workers=1, draw_uniform=True):
        self.result_queue = Queue(maxsize=n_workers * 10)
        self.processors = []
        for i in range(n_workers):
            self.processors.append(
                Process(target=sample_function, args=(User,
                                                      usernum,
                                                      itemnum,
                                                      batch_size,
                                                      maxlen,
                                                      self.result_queue,
                                                      np.random.randint(2e9),
                                                      draw_uniform
                                                      )))
            self.processors[-1].daemon = True
            self.processors[-1].start()

    def next_batch(self):
        return self.result_queue.get()

    def close(self):
        for p in self.processors:
            p.terminate()
            p.join()


# train/val/test data generation
def data_partition(fname):
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    # assume user/item index starting from 1
    f = open('data/%s.txt' % fname, 'r')
    for line in f:
        u, i = line.rstrip().split(' ')
        u = int(u)
        i = int(i)
        usernum = max(u, usernum)
        itemnum = max(i, itemnum)
        User[u].append(i)

    for user in User:
        nfeedback = len(User[user])
        if nfeedback < 3:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])
    return [user_train, user_valid, user_test, usernum, itemnum]

from collections import defaultdict
import random

def data_partition_with_user_split(fname, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    数据划分函数：按照用户划分为训练、验证和测试集。
    
    Args:
        fname (str): 数据文件名。
        train_ratio (float): 用户作为训练集的比例。
        val_ratio (float): 用户作为验证集的比例。
        test_ratio (float): 用户作为测试集的比例。
        seed (int): 随机种子，用于确定用户划分。
        
    Returns:
        train_users (dict): 训练用户及其交互数据。
        val_users (dict): 验证用户及其交互数据。
        test_users (dict): 测试用户及其交互数据。
        usernum (int): 用户数量。
        itemnum (int): 物品数量。
    """
    usernum = 0
    itemnum = 0
    User = defaultdict(list)  # 用户交互数据

    # Step 1: 读取数据
    f = open(f'data/{fname}.txt', 'r')
    for line in f:
        u, i = line.rstrip().split(' ')
        u = int(u)
        i = int(i)
        usernum = max(u, usernum)  # 更新最大用户ID
        itemnum = max(i, itemnum)  # 更新最大物品ID
        User[u].append(i)  # 记录用户交互
    f.close()

    # Step 2: 将用户随机划分为训练集、验证集和测试集
    random.seed(seed)
    all_users = list(User.keys())
    random.shuffle(all_users)  # 随机打乱用户

    num_train = int(train_ratio * len(all_users))
    num_val = int(val_ratio * len(all_users))
    num_test = len(all_users) - num_train - num_val

    train_users = all_users[:num_train]
    val_users = all_users[num_train:num_train + num_val]
    test_users = all_users[num_train + num_val:]

    print(f"Total users: {len(all_users)}, Train: {len(train_users)}, Val: {len(val_users)}, Test: {len(test_users)}")

    # Step 3: 根据用户划分交互数据
    def split_user_data(users):
        user_train = {}
        user_valid = {}
        user_test = {}

        for user in users:
            nfeedback = len(User[user])
            if nfeedback < 3:  # 如果用户的交互数据不足以划分，全部作为训练数据
                user_train[user] = User[user]
                user_valid[user] = []
                user_test[user] = []
            else:
                user_train[user] = User[user][:-2]  # 除最后两个交互外的所有数据
                user_valid[user] = [User[user][-2]]  # 倒数第二个交互
                user_test[user] = [User[user][-1]]  # 最后一个交互
        return user_train, user_valid, user_test

    train_user_train, train_user_valid, train_user_test = split_user_data(train_users)
    val_user_train, val_user_valid, val_user_test = split_user_data(val_users)
    test_user_train, test_user_valid, test_user_test = split_user_data(test_users)

    # Step 4: 返回结果
    return {
        "train": (train_user_train, train_user_valid, train_user_test),
        "val": (val_user_train, val_user_valid, val_user_test),
        "test": (test_user_train, test_user_valid, test_user_test),
        "usernum": usernum,
        "itemnum": itemnum
    }


# TODO: merge evaluate functions for test and val set
# evaluate on test set
def evaluate(model, dataset, args, full_corpus=True):
    [train, valid, test, usernum, itemnum] = copy.deepcopy(dataset)

    NDCG = 0.0
    HT_1 = 0.0
    HT_5 = 0.0
    HT_10 = 0.0
    valid_user = 0.0
    count_sample = 0
    pref_avg_bigger_than_item = 0

    if usernum>10000:
        users = random.sample(range(1, usernum + 1), 10000)
    else:
        users = range(1, usernum + 1)
    for u in users:

        if len(train[u]) < 1 or len(test[u]) < 1: continue

        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        seq[idx] = valid[u][0]
        idx -= 1
        for i in reversed(train[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break
        rated = set(train[u])
        rated.add(0)
        item_idx = [test[u][0]] # target item_idx
        if full_corpus:
            for idx in range(1, itemnum + 1):
                if idx != test[u][0]:
                    item_idx.append(idx)
            #print(len(item_idx))
            #exit()
        else:
            for _ in range(1000):
                if args.draw_negative_sample_uniformly:
                    t = np.random.randint(1, itemnum + 1)
                    while t in rated: t = np.random.randint(1, itemnum + 1)
                else:
                    t = np.random.choice(id_array, size=1, p=prob_array)[0]
                    while t in rated: t = np.random.choice(id_array, size=1, p=prob_array)[0]
                item_idx.append(t)
            
        # Before applying negation, extract only the logits (first output of predict)
        logits_mean, _ = model.predict(*[np.array(l) for l in [[u], [seq], item_idx]])
        predictions = -logits_mean
        predictions = predictions[0] # - for 1st argsort DESC

        rank = predictions.argsort().argsort()[0].item()
        pref_item = [item_idx[i] for i in predictions.argsort()[0:rank+1].tolist()]
        average  = sum(pref_item)/len(pref_item)
        if count_sample < 10:
            count_sample += 1
            print("predictions for u%s"% (u))
            print("prefered item ID list in prediction:", pref_item)
            print("real user item list:",train[u]+valid[u]+test[u])
            print(pref_item[-1])
            print(average)
            

            
        valid_user += 1

        if rank < 10:
            NDCG += 1 / np.log2(rank + 2)
            HT_10 += 1
            if rank < 5:
                HT_5 += 1
                if rank < 1:
                    HT_1 += 1
        if average > pref_item[-1]:
            pref_avg_bigger_than_item += 1

        if valid_user % 100 == 0:
            print('.', end="")
            sys.stdout.flush()
        
    return NDCG / valid_user, HT_10 / valid_user, HT_5 / valid_user, HT_1 / valid_user


# evaluate on val set
def evaluate_valid(model, dataset, args, full_corpus=True):
    [train, valid, test, usernum, itemnum] = copy.deepcopy(dataset)

    NDCG = 0.0
    valid_user = 0.0
    HT_1 = 0.0
    HT_5 = 0.0
    HT_10 = 0.0
    if usernum>1000:
        users = random.sample(range(1, usernum + 1), 1000)
    else:
        users = range(1, usernum + 1)
    for u in users:
        if len(train[u]) < 1 or len(valid[u]) < 1: continue

        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        for i in reversed(train[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break

        rated = set(train[u])
        rated.add(0)
        item_idx = [valid[u][0]]
        if full_corpus:
            for idx in range(1, itemnum + 1):
                if idx != test[u][0]:
                    item_idx.append(idx)
            #print(len(item_idx))
            #exit()
        else:
            for _ in range(1000):
                t = np.random.randint(1, itemnum + 1)
                while t in rated: t = np.random.randint(1, itemnum + 1)
                item_idx.append(t)
        
        # Before applying negation, extract only the logits (first output of predict)
        logits_mean, _ = model.predict(*[np.array(l) for l in [[u], [seq], item_idx]])
        predictions = -logits_mean
        predictions = predictions[0]

        rank = predictions.argsort().argsort()[0].item()

        valid_user += 1

        if rank < 10:
            NDCG += 1 / np.log2(rank + 2)
            HT_10 += 1
            if rank < 5:
                HT_5 += 1
                if rank < 1:
                    HT_1 += 1
        if valid_user % 100 == 0:
            print('.', end="")
            sys.stdout.flush()

    return NDCG / valid_user, HT_10 / valid_user, HT_5 / valid_user, HT_1 / valid_user

# from uncertainty import overall_model_uncertainty, top_k_uncertainty, item_embedding_uncertainty, dimensional_uncertainty

from uncertainty import overall_model_uncertainty, top_k_uncertainty, item_embedding_uncertainty, dimensional_uncertainty
import gc

def evaluate_with_uncertainty(model, dataset, args, k=10, full_corpus=True):
    [train, valid, test, usernum, itemnum] = copy.deepcopy(dataset)
    print("usernum: ",usernum)
    NDCG_5 = 0.0
    NDCG_20 = 0.0
    NDCG_10 = 0.0
    HT_10 = 0.0
    HT_5 = 0.0
    HT_20 = 0.0
    valid_user = 0.0
    uncertainty_scores = {
        "user_id":[],
        "rank": [],
        "uncertainty":[],
        "uncertainty_by_dim":[],
        "seq_embedding_variance": [],  # Variance of input sequence embeddings
    }

    if usernum > 1000:
        users = random.sample(range(1, usernum + 1), 1000)
    else:
        users = range(1, usernum + 1)

    for u in users:
        
        if len(train[u]) < 1 or len(test[u]) < 1:
            continue

        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        seq[idx] = valid[u][0]
        idx -= 1
        for i in reversed(train[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break

        rated = set(train[u])
        rated.add(0)
        item_idx = [test[u][0]]
        # print(item_idx)
       
        if full_corpus:
            for idx in range(1, itemnum + 1):
                if idx != test[u][0]:
                    item_idx.append(idx)
            #print(len(item_idx))
            #exit()
        else:
            for _ in range(1000):
                if args.draw_negative_sample_uniformly:
                    t = np.random.randint(1, itemnum + 1)
                    while t in rated:
                        t = np.random.randint(1, itemnum + 1)
                else:
                    t = np.random.choice(id_array, size=1, p=prob_array)[0]
                    while t in rated:
                        t = np.random.choice(id_array, size=1, p=prob_array)[0]
                item_idx.append(t)
        # Before applying negation, extract only the logits (first output of predict)
        logits_mean, uncertainty_by_model = model.predict(*[np.array(l) for l in [[u], [seq], item_idx]])
        uncertainty_by_model = uncertainty_by_model.squeeze().mean().tolist()
        # print("uncertainty_model: ", uncertainty_by_model.squeeze().mean().tolist())
        predictions = -logits_mean
        # print("predictions: ",predictions)
        predictions = predictions[0]  # - for 1st argsort DESC

        rank = predictions.argsort().argsort()[0].item()
        # Compute uncertainty scores
        target_item_idx = item_idx[0]  # The ground truth item
        top_k_indices = predictions.argsort()[:k]  # Get top-k indices

        # ** Compute variance of embeddings in the input sequence **
        with torch.no_grad():
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=args.device)
            #
            seq_embeddings = model.item_emb(seq_tensor)  # Shape: [maxlen, hidden_units]
            # print("seq_embeddings.shape:", seq_embeddings.shape)
            # print("seq_embeddings:", seq_embeddings)
            valid_seq_embeddings = seq_embeddings[seq_tensor > 0]  # Exclude padding items (ID=0)
            # print("valid_seq_embeddings:", valid_seq_embeddings)
            if valid_seq_embeddings.size(0) > 0:
                if valid_seq_embeddings.size(0) > 5:
                    valid_seq_embeddings = seq_embeddings[-5:, ]
                    #print(valid_seq_embeddings)
                    # Compute mean and variance along the embedding dimension (dim=1)
                    mean = valid_seq_embeddings.mean(dim=1, keepdim=True)  # Shape: [5, 1]
                    variance = valid_seq_embeddings.var(dim=1, keepdim=True, unbiased=False)  # Shape: [5, 1]

                    # Normalize each row (i.e., each sequence embedding) along the embedding dimension
                    epsilon = 1e-8  # Small constant to avoid division by zero
                    normalized_embeddings = (valid_seq_embeddings - mean) / torch.sqrt(variance + epsilon)  # Shape: [5, 50]
                    
                    #print(normalized_embeddings)
                    
                    seq_embedding_variance = torch.var(normalized_embeddings, dim=0).mean().item()      
                    #print(seq_embedding_variance) 
                    #exit()            
                else:   
                    seq_embedding_variance = torch.var(valid_seq_embeddings, dim=0).mean().item()
            else:
                seq_embedding_variance = 0.0  # If no valid embeddings, set variance to 0


        # print("top_k_indices: ", top_k_indices)
        # print("item_idx: ", [item_idx[i] for i in top_k_indices])
        # R_top_k = model.item_emb(torch.LongTensor([item_idx[i] for i in top_k_indices]).to(args.device))
        # print("R_top_k device (R_top_k):", R_top_k.device)
       # Compute sequence embeddings
        seq_numpy = torch.tensor(seq, dtype=torch.long, device=args.device).unsqueeze(0).cpu().numpy()  # Shape: (1, seq_len)
        # print("Tensor device (seq_numpy):", seq_numpy.device)
        log_feats, last_item_variance = model.log2feats(seq_numpy)
        

        rank = int(rank)  # Ensure rank is stored as a Python integer
        last_item_variance =  last_item_variance.detach().cpu().numpy()  # Convert to NumPy
        seq_embedding_variance_np = float(seq_embedding_variance)  # Ensure it's a Python float
        # print("seq_embedding_variance_np: ",seq_embedding_variance_np)
    
        # Store uncertainty scores
        uncertainty_scores["user_id"].append(u)
        uncertainty_scores["rank"].append(rank)
        uncertainty_scores["uncertainty"].append(last_item_variance.mean())
        uncertainty_scores["seq_embedding_variance"].append(seq_embedding_variance_np)  # Variance of sequence embeddings
        uncertainty_scores["uncertainty_by_dim"].append(last_item_variance.tolist()[0])
        #torch.cuda.empty_cache()
        #gc.collect()  # Python garbage collector
        valid_user += 1

        if rank < 20:
            NDCG_20 += 1 / np.log2(rank + 2)
            HT_20 += 1
            if rank < 10:
                HT_10 += 1
                NDCG_10 += 1 / np.log2(rank + 2)
                if rank < 5:
                    HT_5 += 1
                    NDCG_5 += 1 / np.log2(rank + 2)
        
        if valid_user % 100 == 0:
            print('.', end="")
            sys.stdout.flush()
            '''
            with open('./stat_plot/test_query.csv', 'a', newline='') as f:
                writer = csv.writer(f)
                
                rows = zip(
                    uncertainty_scores["user_id"],
                    uncertainty_scores["rank"],
                    uncertainty_scores["uncertainty"],
                    uncertainty_scores["seq_embedding_variance"],
                    uncertainty_scores["uncertainty_by_dim"]
                )
                writer.writerows(rows)  # Write batch to file

            # Clear the batch storage to save memory
            print(uncertainty_scores["uncertainty"])
            print(uncertainty_scores["seq_embedding_variance"])
            uncertainty_scores["user_id"] = []
            uncertainty_scores["rank"] = []
            uncertainty_scores["uncertainty"] = []
            uncertainty_scores["seq_embedding_variance"] = []
            uncertainty_scores["uncertainty_by_dim"] = []
            '''

        # Save any remaining results
    # Save any remaining results
    if uncertainty_scores["user_id"]:
        with open('./stat_plot/test_query1_new_1_20_5.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            rows = zip(
                uncertainty_scores["user_id"],
                uncertainty_scores["rank"],
                uncertainty_scores["uncertainty"],
                uncertainty_scores["seq_embedding_variance"],
                uncertainty_scores["uncertainty_by_dim"]
            )
            writer.writerows(rows)

    # Compute and return overall metrics

    # Store the uncertainty scores in a CSV file
    # store_uncertainty_scores(uncertainty_scores, test, './stat_plot/test_query.csv')

    return NDCG_20 / valid_user, NDCG_10 / valid_user, NDCG_5 / valid_user, HT_20 / valid_user, HT_10 / valid_user, HT_5 / valid_user # uncertainty_scores


