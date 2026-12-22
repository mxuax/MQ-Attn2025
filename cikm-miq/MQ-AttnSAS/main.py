import os
# os.environ['CUDA_LAUNCH_BLOCKING']='1'
import time
import torch
import argparse

from model import SASRecMultiQuery
from utils import *


def str2bool(s):
    if s not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s == 'true'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
parser.add_argument('--train_dir', required=True)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=0.001, type=float)
parser.add_argument('--maxlen', default=200, type=int)
parser.add_argument('--hidden_units', default=120, type=int)
parser.add_argument('--num_blocks', default=2, type=int)
parser.add_argument('--num_epochs', default=200, type=int)
parser.add_argument('--num_heads', default=1, type=int)
parser.add_argument('--query_window', default=5, type=int)
parser.add_argument('--dropout_rate', default=0.2, type=float)
parser.add_argument('--l2_emb', default=0.0, type=float)
parser.add_argument('--device', default='cuda', type=str)
parser.add_argument('--inference_only', default=False, type=str2bool)
parser.add_argument('--state_dict_path', default=None, type=str)
parser.add_argument('--draw_negative_sample_uniformly', default=True, type=str2bool)


args = parser.parse_args()

if not os.path.isdir(args.dataset + '_' + args.train_dir):
    os.makedirs(args.dataset + '_' + args.train_dir)
with open(os.path.join(args.dataset + '_' + args.train_dir, 'args.txt'), 'w') as f:
    f.write('\n'.join([str(k) + ',' + str(v) for k, v in sorted(vars(args).items(), key=lambda x: x[0])]))
f.close()

        
if __name__ == '__main__':

    u2i_index, i2u_index = build_index(args.dataset)
    
    # global dataset
    dataset = data_partition(args.dataset)

    [user_train, user_valid, user_test, usernum, itemnum] = dataset
    print("item num: ", itemnum)
    # num_batch = len(user_train) // args.batch_size # tail? + ((len(user_train) % args.batch_size) != 0)
    num_batch = (len(user_train) - 1) // args.batch_size + 1
    cc = 0.0
    for u in user_train:
        cc += len(user_train[u])
    print('average sequence length: %.2f' % (cc / len(user_train)))
    print('writing logs')
    f = open(os.path.join(args.dataset + '_' + args.train_dir, 'log.txt'), 'w')
    f.write('epoch (val_ndcg, val_hr) (test_ndcg, test_hr)\n')
    print('write logs done')
    
    print("\n--- Running Original Training Workflow ---")
    sampler = WarpSampler(user_train, usernum, itemnum, batch_size=args.batch_size, maxlen=args.maxlen, n_workers=3, draw_uniform=args.draw_negative_sample_uniformly)
    model = SASRecMultiQuery(usernum, itemnum, args).to(args.device) # no ReLU activation in original SASRec implementation?
    
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except:
            pass # just ignore those failed init layers

    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0

    # this fails embedding init 'Embedding' object has no attribute 'dim'
    # model.apply(torch.nn.init.xavier_uniform_)
    print("start training")
    model.train() # enable model training
    
    epoch_start_idx = 1
    if args.state_dict_path is not None:
        # try:
        model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
        if not args.inference_only:
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6:]
            epoch_start_idx = int(tail[:tail.find('.')]) + 1
        # except: # in case your pytorch version is not 1.6 etc., pls debug by pdb if load weights failed
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            print('pdb enabled for your quick check, pls type exit() if you do not need it')
            import pdb; pdb.set_trace()
            
    
    if args.inference_only:
        model.eval()
        # t_test = evaluate(model, dataset, args)
        #print('test (NDCG@10: %.4f, HR@10: %.4f, prf_bias: %.4f)' % (t_test[0], t_test[1], t_test[2]))
        t_test = evaluate_with_uncertainty(model, dataset, args)
        print(t_test)
        print('test (NDCG@20: %.4f, NDCG@10: %.4f, NDCG@5: %.4f, HR@10: %.4f, HR@10: %.4f, HR@5: %.4f)'%
        (t_test[0], t_test[1], t_test[2], t_test[3], t_test[4], t_test[5]))
        # Plot the uncertainty distribution
        
    # ce_criterion = torch.nn.CrossEntropyLoss()
    # https://github.com/NVIDIA/pix2pixHD/issues/9 how could an old bug appear again...
    bce_criterion = torch.nn.BCEWithLogitsLoss() # torch.nn.BCELoss()
    adam_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        if args.inference_only: break # just to decrease identition
        for step in range(num_batch):
            u, seq, pos, neg = sampler.next_batch()  # tuples to ndarray
            
            u, seq, pos, neg = np.array(u), np.array(seq), np.array(pos), np.array(neg)

            # Forward pass
            pos_logits, neg_logits, var = model(u, seq, pos, neg)  # pos_logits/neg_logits: (batch_size,)

            # Labels for BCE loss
            pos_labels = torch.ones(pos_logits.shape, device=args.device)  # (batch_size,)
            neg_labels = torch.zeros(neg_logits.shape, device=args.device)  # (batch_size,)
            
            adam_optimizer.zero_grad()
            # Mask to ignore padding (non-zero positions in 'pos' and 'neg')
            indices = np.where(pos != 0)  # Convert to PyTorch tensor on the correct device
            # print("indices:", indices)
            batch_indices = indices[0]  # Batch indices
            valid_indices = indices[1]  # Sequence indices


            # Compute BCE loss
            loss = bce_criterion(pos_logits[indices], pos_labels[indices])
            loss += bce_criterion(neg_logits[indices], neg_labels[indices])

            for param in model.item_emb.parameters(): loss += args.l2_emb * torch.norm(param)
            loss.backward()
            adam_optimizer.step()
             # Print gradient norms for debugging
            '''
            for name, param in model.named_parameters():
                if param.grad is not None:
                    print(f"Gradient Norm of {name}: {param.grad.norm().item()}")

            adam_optimizer.step()
            '''
            print("loss in epoch {} iteration {}: {}".format(epoch, step, loss.item()))

        if epoch % 10 == 0:
            model.eval()
            t1 = time.time() - t0
            T += t1
            print('Evaluating', end='')
            t_valid = evaluate_valid(model, dataset, args)
            print('valid (NDCG@10: %.4f, HR@10: %.4f, HR@5: %.4f, HR@1: %.4f)'%
            (t_valid[0], t_valid[1], t_valid[2], t_valid[3]))
            t_test = evaluate_with_uncertainty(model, dataset, args)
            print('test (NDCG@20: %.4f, NDCG@10: %.4f, NDCG@5: %.4f, HR@20: %.4f, HR@10: %.4f, HR@5: %.4f)'%
            (t_test[0], t_test[1], t_test[2], t_test[3], t_test[4], t_test[5]))
            

            if t_valid[0] > best_val_ndcg or t_valid[1] > best_val_hr or t_test[0] > best_test_ndcg or t_test[1] > best_test_hr:
                best_val_ndcg = max(t_valid[0], best_val_ndcg)
                best_val_hr = max(t_valid[1], best_val_hr)
                best_test_ndcg = max(t_test[0], best_test_ndcg)
                best_test_hr = max(t_test[1], best_test_hr)
                folder = args.dataset + '_' + args.train_dir
                if args.draw_negative_sample_uniformly:
                    fname = 'SASRecMultiQuery.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
                    fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
                else:
                    fname = 'SASRecMultiQuery.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.nsDrawByDistribution.pth'
                    fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
                torch.save(model.state_dict(), os.path.join(folder, fname))

            f.write(str(epoch) + ' ' + str(t_valid) + ' ' + str(t_test) + '\n')
            f.flush()
            t0 = time.time()
            model.train()
    
        if epoch == args.num_epochs:
            folder = args.dataset + '_' + args.train_dir
            if args.draw_negative_sample_uniformly:
                    fname = 'SASRecMultiQuery.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.pth'
                    fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
            else:
                fname = 'SASRecMultiQuery.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}.nsDrawByDistribution.pth'
                fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
            torch.save(model.state_dict(), os.path.join(folder, fname))
    
    f.close()
    sampler.close()
    print("Done")
