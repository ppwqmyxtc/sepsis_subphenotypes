import pickle
import pandas as pd
import numpy as np
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import matplotlib.pyplot as plt
import scipy.sparse as sp
import random
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from torch.nn.parameter import Parameter
from gnn_gat import GraphAttentionLayer
from mpl_toolkits import mplot3d
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, auc


def parse_arguments(parser):
    parser = argparse.ArgumentParser(description='train', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--label_file', type=str, default='data/new_sepsis_label.xlsx')
    parser.add_argument('--graph_file', type=str, default='data/diagnosis_lab_graph.txt')
    parser.add_argument('--blood_file', type=str, default='data/blood_matrix1.pickle')
    parser.add_argument('--circulatory_file', type=str, default='data/circulatory_matrix1.pickle')
    parser.add_argument('--digestive_file', type=str, default='data/digestive_matrix1.pickle')
    parser.add_argument('--endocrine_file', type=str, default='data/endocrine_matrix1.pickle')
    parser.add_argument('--genitourinary_file', type=str, default='data/genitourinary_matrix1.pickle')
    parser.add_argument('--mental_file', type=str, default='data/mental_matrix1.pickle')
    parser.add_argument('--respiratory_file', type=str, default='data/respiratory_matrix1.pickle')
    parser.add_argument('--lab_train_file', type=str, default='data/lab_train_12.pickle',
                        help='The path of lab train data')
    parser.add_argument('--lab_val_file', type=str, default='data/lab_val_12.pickle',
                        help='The path of lab val data')
    parser.add_argument('--lab_test_file', type=str, default='data/lab_test_12.pickle',
                        help='The path of lab test data')
    parser.add_argument('--static_train_file', type=str, default='data/static_train.pickle',
                        help='The path of static train data')
    parser.add_argument('--static_val_file', type=str, default='data/static_val.pickle',
                        help='The path of static val data')
    parser.add_argument('--static_test_file', type=str, default='data/static_test.pickle',
                        help='The path of static test data')
    parser.add_argument('--pretrain_path', type=str, default='data/finall_pregatcvae_41.pkl', #predgat_12.pkl
                        help='The path of static test data')

    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--epoch_num', type=int, default=1000, help='epoch num')
    parser.add_argument('--train_num', type=int, default=1, help='train num')
    parser.add_argument('--n_clusters', type=int, default=3)
    parser.add_argument('--hidden1_dim', type=int, default=32)
    parser.add_argument('--embedding_size', type=int, default=16)
    parser.add_argument('--weight_decay', type=int, default=0.0005)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--nodes_num', type=int, default=13)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--emb_dim', type=int, default=32)

    args = parser.parse_args()
    return args


def split_data(all_data, all_label):
    train_matrix_, test_matrix, train_label_, test_label = train_test_split(all_data, all_label,
                                                                                                test_size=0.2,
                                                                                                stratify=all_label,
                                                                                                random_state=2)
    train_matrix, val_matrix, train_label, val_label = train_test_split(train_matrix_, train_label_,
                                                                                                test_size=0.25,
                                                                                                stratify=train_label_,
                                                                                                random_state=2)
    return train_matrix, val_matrix, test_matrix, train_label, val_label, test_label


def normalizex(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def load_graph(dataset, n):
    idx = np.array([i for i in range(n)], dtype=np.int32)
    idx_map = {j: i for i, j in enumerate(idx)}

    edges_unordered = np.genfromtxt(dataset, dtype=np.int32)
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                     dtype=np.int32).reshape(edges_unordered.shape)

    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(n, n), dtype=np.float32)

    adj_noeye = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = adj_noeye + sp.eye(adj_noeye.shape[0])
    adj = normalizex(adj)
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    adj_label = sparse_mx_to_torch_sparse_tensor(adj_noeye)
    return adj, adj_label


class ScaledDotProductAttention(nn.Module):
    def __init__(self, attention_dropout=0.0):
        super(ScaledDotProductAttention, self).__init__()
        self.dropout = nn.Dropout(attention_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, scale=None, attn_mask=None):
        attention = torch.bmm(q, k.transpose(1, 2))
        if scale:
            attention = attention * scale
        if attn_mask is not None:
            attention = attention.masked_fill_(attn_mask, -np.inf)  # 对MASK中True的地方用value代替
        attention = self.softmax(attention)
        attention = self.dropout(attention)
        context = torch.bmm(attention, v)
        return context, attention


class PositionalWiseFeedForward(nn.Module):
    def __init__(self, model_dim=512, ffn_dim=1024, dropout=0.0):
        super(PositionalWiseFeedForward, self).__init__()
        self.w1 = nn.Conv1d(model_dim, ffn_dim, 1)
        self.w2 = nn.Conv1d(ffn_dim, model_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        output = x.transpose(1, 2)
        output = self.w2(F.relu(self.w1(output)))
        output = self.dropout(output.transpose(1, 2))
        # print('out_fft', output.shape)
        # add residual and norm layer
        output = self.layer_norm(x + output)
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim=256, num_heads=4, dropout=0.0):
        super(MultiHeadAttention, self).__init__()
        self.dim_per_head = model_dim // num_heads
        self.num_heads = num_heads
        self.linear_k = nn.Linear(model_dim, self.dim_per_head * num_heads)
        self.linear_v = nn.Linear(model_dim, self.dim_per_head * num_heads)
        self.linear_q = nn.Linear(model_dim, self.dim_per_head * num_heads)

        self.dot_product_attention = ScaledDotProductAttention(dropout)
        self.linear_final = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, key, value, query, attn_mask=None):
        residual = query
        dim_per_head = self.dim_per_head
        # print('dim_per_head', dim_per_head)
        num_heads = self.num_heads
        batch_size = key.size(0)

        key = self.linear_k(key)
        value = self.linear_v(value)
        query = self.linear_q(query)

        key = key.view(batch_size * num_heads, -1, dim_per_head)
        value = value.view(batch_size * num_heads, -1, dim_per_head)
        query = query.view(batch_size * num_heads, -1, dim_per_head)

        if attn_mask is not None:
            attn_mask = attn_mask.repeat(num_heads, 1, 1)  # (batch*num_head)

        scale = (key.size(-1)) ** -0.5
        context, attention = self.dot_product_attention(query, key, value, scale, attn_mask)
        context = context.view(batch_size, -1, dim_per_head * num_heads)
        output = self.linear_final(context)
        output = self.dropout(output)
        output = self.layer_norm(residual + output)

        return output, attention


class EncoderLayer(nn.Module):
    def __init__(self, model_dim=512, num_heads=8, ffn_dim=1024, dropout=0.0):
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(model_dim, num_heads, dropout)
        self.feed_forward = PositionalWiseFeedForward(model_dim, ffn_dim, dropout)

    def forward(self, inputs, attn_mask=None):
        # self attention
        context, attention = self.attention(inputs, inputs, inputs, attn_mask)
        # feed forward network
        output = self.feed_forward(context)
        return output, attention


class CVAEcoder(nn.Module):
    """Implementation of CVAE(Conditional Variational Auto-Encoder)"""
    def __init__(self, nodes_num, feature_size, matrix_size, emb_dim, hidden_size, embedding_size, alpha,
                 n_clusters, n_enc_1, n_dec_1, n_input, n_z, class_size):
        super(CVAEcoder, self).__init__()
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.alpha = alpha
        self.feature_size = feature_size
        self.matrix_size = matrix_size
        self.n_clusters = n_clusters
        self.emb_dim = emb_dim
        self.nodes_num = nodes_num

        self.embedding_blood = nn.Linear(matrix_size[0], emb_dim)
        self.embedding_circul = nn.Linear(matrix_size[1], emb_dim)
        self.embedding_digest = nn.Linear(matrix_size[2], emb_dim)
        self.embedding_genit = nn.Linear(matrix_size[3], emb_dim)
        self.embedding_mental = nn.Linear(matrix_size[4], emb_dim)
        self.embedding_respir = nn.Linear(matrix_size[5], emb_dim)
        self.embedding_static = nn.Linear(matrix_size[6], emb_dim)

        self.embedding_blood_f = nn.Linear(feature_size[0], emb_dim)
        self.embedding_circul_f = nn.Linear(feature_size[1], emb_dim)
        self.embedding_digest_f = nn.Linear(feature_size[2], emb_dim)
        self.embedding_genit_f = nn.Linear(feature_size[3], emb_dim)
        self.embedding_mental_f = nn.Linear(feature_size[4], emb_dim)
        self.embedding_respir_f = nn.Linear(feature_size[5], emb_dim)

        self.enhance_layer_z = nn.Linear(n_clusters * 13, n_clusters)
        self.fc1 = nn.Linear(n_input + class_size, n_enc_1)
        self.fc2 = nn.Linear(n_enc_1, 32)
        self.fc2_mu = nn.Linear(32, n_z)
        self.fc2_log_std = nn.Linear(32, n_z)
        self.fc3 = nn.Linear(n_z + class_size, 32)
        self.fc4 = nn.Linear(32, n_dec_1)
        self.fc5 = nn.Linear(n_dec_1, n_input)

    def encode(self, x, y):
        y1 = torch.unsqueeze(y, 1)
        y1 = torch.tile(y1, [1, 13, 1])
        # print(y1.shape)
        tra1 = F.relu(self.fc1(torch.cat([x,  y1], dim=2)))
        tra2 = F.relu(self.fc2(tra1))
        mu = self.fc2_mu(tra2)
        log_std = self.fc2_log_std(tra2)
        return tra1, tra2, mu, log_std

    def decode(self, z, y):
        y1 = torch.unsqueeze(y, 1)
        y1 = torch.tile(y1, [1, 13, 1])
        h3 = F.relu(self.fc3(torch.cat([z, y1], dim=2)))
        h4 = F.relu(self.fc4(h3))
        recon = self.fc5(h4)
        return recon

    def reparametrize(self, mu, log_std):
        std = torch.exp(log_std)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def forward(self, x_all, x_lab, x_static, y):
        e_b = self.embedding_blood(x_all[:, 0:self.matrix_size[0]])
        e_c = self.embedding_circul(x_all[:, self.matrix_size[0] : self.matrix_size[0] + self.matrix_size[1]])
        e_d = self.embedding_digest(x_all[:, self.matrix_size[0] + self.matrix_size[1]:self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2]])
        e_g = self.embedding_genit(x_all[:, self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2]:
                                            self.matrix_size[0] +self.matrix_size[1] +self.matrix_size[2] +self.matrix_size[3]])
        e_m = self.embedding_mental(x_all[:,self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2] + self.matrix_size[3]:
                                            self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2] +self.matrix_size[3] + self.matrix_size[4]])
        e_r = self.embedding_respir(x_all[:,self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2] + self.matrix_size[3] + self.matrix_size[4]:self.matrix_size[0] + self.matrix_size[1] + self.matrix_size[2] + self.matrix_size[3] +self.matrix_size[4] + self.matrix_size[5]])
        e_s = self.embedding_static(x_static)

        e_b_f = self.embedding_blood_f(x_lab[:, 0:self.feature_size[0]])
        e_c_f = self.embedding_circul_f(x_lab[:, self.feature_size[0]:self.feature_size[0] + self.feature_size[1]])
        e_d_f = self.embedding_digest_f(x_lab[:, self.feature_size[0] + self.feature_size[1]:self.feature_size[0] +self.feature_size[1] +self.feature_size[2]])
        e_g_f = self.embedding_genit_f(x_lab[:, self.feature_size[0] + self.feature_size[1] + self.feature_size[2]:
                                                self.feature_size[0] + self.feature_size[1] + self.feature_size[2] +self.feature_size[3]])
        e_m_f = self.embedding_mental_f(x_lab[:, self.feature_size[0] + self.feature_size[1]  + self.feature_size[2] + self.feature_size[3]:
                                                 self.feature_size[0] + self.feature_size[1] + self.feature_size[2] + self.feature_size[3] + 1])
        # e_m_f = self.embedding_mental_f(x_lab[:, self.feature_size[0] + self.feature_size[1] - self.feature_size[4]:self.feature_size[0] + self.feature_size[1]])
        e_r_f = self.embedding_respir_f(x_lab[:, self.feature_size[0] + self.feature_size[1] + self.feature_size[2] + self.feature_size[3] + 1:])

        x = torch.cat((e_b.unsqueeze(1), e_c.unsqueeze(1), e_d.unsqueeze(1), e_g.unsqueeze(1),
                       e_m.unsqueeze(1), e_r.unsqueeze(1), e_s.unsqueeze(1), e_b_f.unsqueeze(1),
                       e_c_f.unsqueeze(1), e_d_f.unsqueeze(1), e_g_f.unsqueeze(1), e_m_f.unsqueeze(1), e_r_f.unsqueeze(1)), 1)

        tra1, tra2, mu, log_std = self.encode(x, y)
        z = self.reparametrize(mu, log_std)
        recon = self.decode(z, y)

        # z1 = nn.AvgPool2d(kernel_size=(z.shape[1], 1))(z).squeeze(1)
        return recon, tra1, tra2, z, mu, log_std, x


class LSTMClass(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LSTMClass, self).__init__()
        self.lstmcell = nn.LSTMCell(input_size, hidden_size)
        self.seq_len = 12

    def forward(self, x1, hx, cx):
        hx_, cx_ = self.lstmcell(x1, (hx, cx))
        return hx_, cx_


class GraphCluster(nn.Module):
    def __init__(self, nodes_num, feature_size, matrix_size, emb_dim, num_features, hidden_size, embedding_size, alpha, n_clusters):
        super(GraphCluster, self).__init__()

        self.vaecoder = CVAEcoder(nodes_num, feature_size, matrix_size, emb_dim, hidden_size, embedding_size, alpha, n_clusters, n_enc_1=64, n_dec_1=64, n_input=args.emb_dim, n_z=args.n_clusters, class_size=2)
        # self.vaecoder.load_state_dict(torch.load(args.pretrain_path, map_location='cpu'))

        self.encoder_layers1 = nn.ModuleList([EncoderLayer(64 * 2, 1, 64 * 2, 0.5) for _ in range(1)])
        self.encoder_layers2 = nn.ModuleList([EncoderLayer(32 * 2, 1, 64, 0.5) for _ in range(1)])
        self.encoder_layers3 = nn.ModuleList([EncoderLayer(16 + n_clusters, 1, 64, 0.5) for _ in range(1)])

        self.gnn_1 = GraphAttentionLayer(num_features, 64, alpha)
        self.gnn_2 = GraphAttentionLayer(64, 32, alpha)
        self.gnn_3 = GraphAttentionLayer(32, embedding_size, alpha)
        self.gnn_4 = GraphAttentionLayer(embedding_size, 4, alpha)

        self.n_clusters = n_clusters

    def forward(self, x_all, x_lab, x_static, adj, y):
        x_bar, tra1, tra2, z, mean, logvar, x = self.vaecoder(x_all, x_lab, x_static, y)
        h, attention = self.gnn_1(x, adj)

        for encoder1 in self.encoder_layers1:
            output_1, attention1 = encoder1(torch.cat((h, tra1), 2))
            gate_1 = output_1[:, :, :64]
        h, _ = self.gnn_2(gate_1, adj)

        for encoder2 in self.encoder_layers2:
            output_2, attention2 = encoder2(torch.cat((h, tra2), 2))
            gate_2 = output_2[:, :, :32]
        h, _ = self.gnn_3(gate_2, adj)

        for encoder3 in self.encoder_layers3:
            output_3, attention3 = encoder3(torch.cat((h, z), 2))
            gate_3 = output_3[:, :, :16]
        h, _ = self.gnn_4(gate_3, adj)
        # h = F.normalize(h, p=2, dim=1)
        h1 = nn.AvgPool2d(kernel_size=(1, h.shape[2]))(h).squeeze(2)
        h = nn.AvgPool2d(kernel_size=(h.shape[1], 1))(h).squeeze(1)

        A_pred = dot_product_decode(h1)
        z = nn.AvgPool2d(kernel_size=(z.shape[1], 1))(z).squeeze(1)
        # z = self.enhance_layer1(z.view(-1, 13 * self.n_clusters))
        # h = self.enhance_layer2(h.view(-1, 13 * self.n_clusters))
        sigma = 0.5
        predict = F.softmax(h, dim=1)
        return x, x_bar, predict, z, h, mean, logvar, A_pred


def dot_product_decode(Z):
    A_pred = torch.sigmoid(torch.matmul(Z.t(), Z))
    return A_pred


class DynamicCluster(nn.Module):
    def __init__(self, nodes_num, feature_size, matrix_size, emb_dim, num_features, hidden_size, embedding_size, alpha, n_clusters, seq_len):
        super(DynamicCluster, self).__init__()
        self.graphcluster = GraphCluster(nodes_num, feature_size, matrix_size, emb_dim, num_features, hidden_size, embedding_size, alpha, n_clusters)
        self.lstmmodel = LSTMClass(4, 8)
        self.lstmmodel1 = LSTMClass(33, 8)
        self.batch_size = 32
        self.hidden_size = 8
        self.seq_len = seq_len
        self.feature_num = 33
        self.classify1 = nn.Linear(8, 2)
        self.classify = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_all, x_lab, x_static, adj):
        # print('x_lab:', x_lab.shape)
        hx = torch.zeros([self.batch_size, self.hidden_size], dtype=torch.float)
        cx = torch.zeros([self.batch_size, self.hidden_size], dtype=torch.float)
        # hx_list = []
        hx, cx = self.lstmmodel1(x_lab[:, 0:self.feature_num], hx, cx)
        # p_y_pre = self.sigmoid(self.classify1(hx))
        for i in range(self.seq_len):
            p_y_ = F.softmax(self.classify1(hx), dim=1)
            p_y_ = p_y_.argmax(1)
            p_y_ = to_one_hot(p_y_.reshape(-1, 1), num_class=2)
            x_lab_ = x_lab[:, i*self.feature_num:(i+1)*self.feature_num]
            x, x_bar, predict, z, h, mean, logvar, A_pred = self.graphcluster(x_all, x_lab_, x_static, adj, p_y_)
            hx, cx = self.lstmmodel(h, hx, cx)

        p_y1 = self.sigmoid(self.classify(hx))
        return x, x_bar, predict, z, h, mean, logvar, p_y1, A_pred


class Dynamicmodel(nn.Module):
    def __init__(self, nodes_num, feature_size, matrix_size, emb_dim, num_features, hidden_size, embedding_size, alpha, n_clusters, seq_len):
        super(Dynamicmodel, self).__init__()
        self.v = 1
        self.dynamic_model = DynamicCluster(nodes_num, feature_size, matrix_size, emb_dim, num_features, hidden_size, embedding_size, alpha, n_clusters, seq_len)
        self.cluster_layer = Parameter(torch.Tensor(n_clusters, embedding_size))
        nn.init.xavier_normal_(self.cluster_layer.data)

    def forward(self, x_all, x_lab, x_static, adj):
        x, x_bar, predict, z, h, mean, logvar, p_y, A_pred = self.dynamic_model(x_all, x_lab, x_static, adj)
        q = 1.0 / (1.0 + torch.sum(torch.pow(h.unsqueeze(1) - self.cluster_layer, 2), 2) / self.v)
        q = q.pow((self.v + 1.0) / 2.0)
        q = (q.t() / torch.sum(q, 1)).t()  # q torch.Size([6108, 3])

        return x, x_bar, q, predict, z, h, mean, logvar, p_y, A_pred


def target_distribution(q):
    weight = q**2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()


def caclute_test(batch_size, model, nodes, nodes_lab, nodes_static, label, adj):
    model.eval()
    adj_label_y = to_one_hot(label.reshape(-1, 1), num_class=2)
    n_batches = int(np.floor(float(len(nodes)) / float(batch_size)))
    loss_test = []
    p_y_list = []
    label_test_list = []
    sscore_list1 = []
    sscore_list2 = []
    sscore_list3 = []
    res1_list = []
    res2_list = []
    x_test_list = []
    attention_list = []
    batch_matrix_list = []
    p_y_x_lsit=[]
    for index in range(n_batches):
        batch_matrix = nodes[batch_size * index: batch_size * (index + 1)]
        batch_labels = label[batch_size * index: batch_size * (index + 1)]
        batch_static = nodes_static[batch_size * index: batch_size * (index + 1)]
        batch_lab = nodes_lab[batch_size * index: batch_size * (index + 1)]

        batch_labels_y = to_one_hot(batch_labels.reshape(-1, 1), num_class=2)
        # update_interval
        x_orig, x_bar, tmp_q, pred, z, h, mean, logvar, p_y, A_pred = model(batch_matrix, batch_lab, batch_static, adj)

        tmp_q = tmp_q.data
        p = target_distribution(tmp_q)
        # p2 = target_distribution(q2.data)
        res1 = tmp_q.cpu().numpy().argmax(1)  # Q
        res2 = pred.data.cpu().numpy().argmax(1)  # Z
        res3 = p.data.cpu().numpy().argmax(1)  # P

        label_test_list.append(np.array(batch_labels))
        p_y_list.append(p_y.detach().numpy())
        x_ = h.data.cpu().numpy() # z.data.cpu().numpy()/batch_matrix.reshape(-1, 3 * args.input_dim)
        res1_list.append(res1)
        res2_list.append(res2)
        x_test_list.append(x_)

        p_y_x_lsit.append(p_y.detach().numpy())
        batch_matrix_list.append(x_orig.reshape(-1, args.nodes_num*args.emb_dim).detach().numpy())

    return label_test_list, p_y_list, sscore_list1, sscore_list2, sscore_list3, res1_list,res2_list, x_test_list,  batch_matrix_list, p_y_x_lsit


def calculate_performance(true_label, predict_score, predict_label):
    cmp_one = np.ones_like(true_label)
    cmp_zero = np.zeros_like(true_label)
    fprs, tprs, thresholds = roc_curve(true_label, predict_score)
    auc_roc = roc_auc_score(true_label, predict_score)
    sen = np.sum(np.equal(true_label, cmp_one) & np.equal(predict_label, cmp_one)) / np.sum(
        np.equal(true_label, cmp_one))
    spe = np.sum(np.equal(true_label, cmp_zero) & np.equal(predict_label, cmp_zero)) / np.sum(
        np.equal(true_label, cmp_zero))
    acc = np.mean(np.equal(true_label, predict_label))

    precisions, recalls, ths = precision_recall_curve(true_label, predict_score)
    auc_prc = auc(recalls, precisions)
    recall = sen
    precision = np.sum(np.equal(true_label, cmp_one) & np.equal(predict_label, cmp_one)) / np.sum(
        np.equal(predict_label, cmp_one))
    f1 = 2 * precision * recall / (precision + recall)
    return  auc_roc, sen, spe, acc, auc_prc, recall, precision, f1


def summary_results(groups_auc, groups_sen, groups_spe, groups_acc, groups_auc_prc, groups_recall, groups_precison, groups_f1, groups_sse,
                    groups_si, groups_dbi, groups_ch, groups_si1, groups_dbi1, groups_ch1):
    results = [np.mean(groups_auc, axis=0),
            np.mean(groups_sen,axis=0),
            np.mean(groups_spe,axis=0),
            np.mean(groups_acc,axis=0),
            np.mean(groups_auc_prc, axis=0),
            np.mean(groups_recall, axis=0),
            np.mean(groups_precison, axis=0),
            np.mean(groups_f1, axis=0),
            np.mean(groups_sse, axis=0),
            np.mean(groups_si, axis=0),
            np.mean(groups_dbi, axis=0),
            np.mean(groups_ch, axis=0),
            np.mean(groups_si1, axis=0),
            np.mean(groups_dbi1, axis=0),
            np.mean(groups_ch1, axis=0),

            np.std(groups_auc,axis=0),
            np.std(groups_sen,axis=0),
            np.std(groups_spe,axis=0),
            np.std(groups_acc,axis=0),
            np.std(groups_auc_prc, axis=0),
            np.std(groups_recall, axis=0),
            np.std(groups_precison, axis=0),
            np.std(groups_f1, axis=0),
            np.std(groups_sse, axis=0),
            np.std(groups_si, axis=0),
            np.std(groups_dbi, axis=0),
            np.std(groups_ch, axis=0),
            np.std(groups_si1, axis=0),
            np.std(groups_dbi1, axis=0),
            np.std(groups_ch1, axis=0)
            ]
    return results


def loss_function_vae(recon_x, x, mean, logvar):
    recon_loss = F.mse_loss(recon_x, x)# binary , size_average=False
    kl_div = -0.5*torch.sum(1+logvar-mean.pow(2)-logvar.exp())
    return recon_loss + 0.05*kl_div


def to_one_hot(labels: torch.Tensor, num_class: int):
    # print(labels.shape, labels.type())
    # print(labels)
    labels = labels.long()

    y = torch.zeros(labels.shape[0], num_class)
    for i, label in enumerate(labels):
        y[i, label] = 1
    return y


def model_train(matrix_size, batch_size, nodes_new_train, nodes_new_test, lab_new_train, lab_new_test,
                nodes_static_train, nodes_static_test, label_train, label_test, adj, adj_label, seq_num):
    nodes_new_train = torch.Tensor(nodes_new_train)
    label_train = torch.Tensor(label_train)
    nodes_new_test = torch.Tensor(nodes_new_test)
    label_test = torch.Tensor(label_test)
    nodes_lab_train = torch.Tensor(lab_new_train)
    nodes_lab_test = torch.Tensor(lab_new_test)
    nodes_static_train = torch.Tensor(nodes_static_train)
    nodes_static_test = torch.Tensor(nodes_static_test)

    print('Construct model...')
    feature_size = [4, 18, 1, 2, 1, 7]
    model = Dynamicmodel(nodes_num=args.nodes_num, feature_size=feature_size, matrix_size=matrix_size, emb_dim=args.emb_dim, num_features=args.emb_dim, hidden_size=args.hidden1_dim,
                         embedding_size=args.embedding_size, alpha=args.alpha, n_clusters=args.n_clusters, seq_len=seq_num)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_batches = int(np.floor(float(len(nodes_new_train)) / float(batch_size)))

    with torch.no_grad():
        label_train_y = to_one_hot(label_train.reshape(-1, 1), num_class=2)
        x, x_bar, predict, z, h, mean, logvar, A_pred = model.dynamic_model.graphcluster(nodes_new_train, nodes_lab_train[:, 0*33:1*33], nodes_static_train, adj, label_train_y)#
    kmeans = KMeans(n_clusters=args.n_clusters, init='k-means++', random_state=2023)
    y_pred = kmeans.fit_predict(h.data.cpu().numpy())
    model.cluster_layer.data = torch.tensor(kmeans.cluster_centers_)
    SSE_score = kmeans.inertia_
    SI_score = silhouette_score(h.data.cpu().numpy(), y_pred)
    DBI_score = davies_bouldin_score(h.data.cpu().numpy(), y_pred)
    CH_score = calinski_harabasz_score(h.data.cpu().numpy(), y_pred)

    loss_list = []
    auc_train = []
    auc_test = []
    print('training start...')
    model.train()
    for epoch in range(100):
        samples = random.sample(range(n_batches), 32)
        for index in samples:
            batch_matrix = nodes_new_train[batch_size * index: batch_size * (index + 1)]
            batch_labels = label_train[batch_size * index: batch_size * (index + 1)]
            batch_lab = nodes_lab_train[batch_size * index: batch_size * (index + 1)]
            batch_static = nodes_static_train[batch_size * index: batch_size * (index + 1)]

            x_orig, x_bar, tmp_q, pred, z, h, mean, logvar, p_y, A_pred = model(batch_matrix, batch_lab, batch_static, adj)

            tmp_q = tmp_q.data
            p = target_distribution(tmp_q)

            res1 = tmp_q.cpu().numpy().argmax(1)
            res2 = pred.data.cpu().numpy().argmax(1)
            res3 = p.data.cpu().numpy().argmax(1)

            # ce_loss = F.kl_div(pred.log(), p, reduction='batchmean')
            kl_loss = F.kl_div(tmp_q.log(), p, reduction='batchmean')
            re_loss = loss_function_vae(x_bar, x_orig, mean, logvar)
            bi_loss = F.binary_cross_entropy(p_y.squeeze(), batch_labels)
            # bi_loss2 = F.binary_cross_entropy(p_y_pre.squeeze(), batch_labels)
            g_loss = F.binary_cross_entropy(A_pred.view(-1), adj.view(-1))

            loss = kl_loss + 0.05*re_loss + 0.03*bi_loss + 0.001*g_loss#+0.01*ce_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            auc_roc = roc_auc_score(np.array(batch_labels).reshape([-1, 1]), p_y.detach().numpy().reshape([-1, 1]))
            auc_roc_list.append(auc_roc)

        auc_train.append(np.mean(auc_roc_list))
        if epoch % 10 == 0:
            print(epoch)

    print('test start...')
    label_test_list, p_y_list, \
    sscore_list1_test, sscore_list2_test, sscore_list3_test, \
    res1_test, res2_test, x_test, test_matrix_list, p_y_x_lsit = caclute_test(batch_size, model,
                                                                              nodes_new_test,
                                                                              nodes_lab_test,
                                                                              nodes_static_test,
                                                                              label_test,
                                                                              adj)

    auc_roc_test = roc_auc_score(np.array(label_test_list).reshape([-1, 1]), np.array(p_y_list).reshape([-1, 1]))
    node_num = args.nodes_num

    pred_score = np.array(p_y_list).reshape([-1, 1])
    label_test_ = np.array(label_test_list).reshape([-1, 1])
    fpr, tpr, thresholds = roc_curve(label_test_, pred_score)
    gmean = np.sqrt(tpr * (1 - fpr))


    index = np.argmax(gmean)
    thresholdOpt = round(thresholds[index], ndigits=4)
    gmeanOpt = round(gmean[index], ndigits=4)
    fprOpt = round(fpr[index], ndigits=4)
    tprOpt = round(tpr[index], ndigits=4)

    pred_test_label = (pred_score >= thresholdOpt)
    pred_test_label = [int(item) for item in pred_test_label]
    pred_test_label = np.array(pred_test_label).reshape([-1, 1])
    acc_test = np.mean(np.equal(label_test_, pred_test_label))
    auc_roc, sen, spe, acc, auc_prc, recall, precision, f1 = calculate_performance(label_test_, pred_score, pred_test_label)
    p_y_x = np.array(x_test).reshape(-1, 4)
    kmeans = KMeans(n_clusters=args.n_clusters, init='k-means++', random_state=1)
    result_list = kmeans.fit_predict(p_y_x)
    SI_score = silhouette_score(p_y_x, result_list)
    DBI_score = davies_bouldin_score(p_y_x, result_list)
    print('SI_score, DBI_score', SI_score, DBI_score)
    return auc_roc, sen, spe, acc, auc_prc, recall, precision, f1, SSE_score, SI_score, DBI_score, CH_score, \
           SI_score, DBI_score, CH_score, label_test_, pred_score, pred_test_label, result_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = parse_arguments(parser)
    seed = 2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print('load label...')
    label = pd.read_excel(args.label_file)
    label = np.array(label)[:, 1]
    print('load graph adj...')
    adj_all, adj_all_label = load_graph(args.graph_file, args.nodes_num)
    adj_all = adj_all.to_dense()

    tra_lab = pickle.load(open(args.lab_train_file, 'rb'))
    val_lab = pickle.load(open(args.lab_val_file, 'rb') )
    tes_lab = pickle.load(open(args.lab_test_file, 'rb'))

    tra_static = pickle.load(open(args.static_train_file, 'rb'))
    val_static = pickle.load(open(args.static_val_file, 'rb'))
    tes_static = pickle.load(open(args.static_test_file, 'rb'))

    print('load matrix...')
    blood_matrix = pickle.load(open(args.blood_file, 'rb'))
    circulatory_matrix = pickle.load(open(args.circulatory_file, 'rb'))
    digestive_matrix = pickle.load(open(args.digestive_file, 'rb'))
    endocrine_matrix = pickle.load(open(args.endocrine_file, 'rb'))
    genitourinary_matrix = pickle.load(open(args.genitourinary_file, 'rb'))
    mental_matrix = pickle.load(open(args.mental_file, 'rb'))
    respiratory_matrix = pickle.load(open(args.respiratory_file, 'rb'))

    matrix_size_list = [blood_matrix.shape[1], circulatory_matrix.shape[1],
                   digestive_matrix.shape[1], genitourinary_matrix.shape[1],
                   endocrine_matrix.shape[1], respiratory_matrix.shape[1], tra_static.shape[1]]

    diagnosis_matrix = np.concatenate([blood_matrix, circulatory_matrix, digestive_matrix, genitourinary_matrix, endocrine_matrix, respiratory_matrix], axis=1)

    train_matrix, val_matrix, test_matrix, train_label, val_label, test_label = split_data(diagnosis_matrix, label)

    print('training model...')
    for cluster_num in range(3, 4):
        args.n_clusters = cluster_num
        for seq_i in range(12, 13, 4):
            if seq_i == 0:
                seq_i = 1
            auc_roc_list = []
            sen_list = []
            spe_list = []
            acc_list = []
            auc_prc_list = []
            recall_list = []
            precision_list = []
            f1_list = []
            SSE_score_list = []
            SI_score_list = []
            DBI_score_list = []
            CH_score_list = []
            SI_score_list1 = []
            DBI_score_list1 = []
            CH_score_list1 = []
            for f in range(args.train_num):
                print('################ train time ################:', cluster_num, seq_i, f)
                auc_roc, sen, spe, \
                acc, auc_prc, recall, precision, f1, \
                SSE_score, SI_score, DBI_score, CH_score, SI_score1, DBI_score1, CH_score1, \
                label_test_, pred_score, pred_test_label, result_list = model_train(matrix_size=matrix_size_list,
                                                                                    batch_size=args.batch_size,
                                                                                    nodes_new_train=train_matrix,
                                                                                    nodes_new_test=test_matrix,
                                                                                    lab_new_train=tra_lab,
                                                                                    lab_new_test=tes_lab,
                                                                                    nodes_static_train=tra_static,
                                                                                    nodes_static_test=tes_static,
                                                                                    label_train=train_label,
                                                                                    label_test=test_label,
                                                                                    adj=adj_all,
                                                                                    adj_label=adj_all_label,
                                                                                    seq_num=seq_i)
                auc_roc_list.append(auc_roc)
                sen_list.append(sen)
                spe_list.append(spe)
                acc_list.append(acc)
                auc_prc_list.append(auc_prc)
                recall_list.append(recall)
                precision_list.append(precision)
                f1_list.append(f1)
                SSE_score_list.append(SSE_score)
                SI_score_list.append(SI_score)
                DBI_score_list.append(DBI_score)
                CH_score_list.append(CH_score)
                SI_score_list1.append(SI_score1)
                DBI_score_list1.append(DBI_score1)
                CH_score_list1.append(CH_score1)
            results_list = summary_results(groups_auc=auc_roc_list,
                                           groups_sen=sen_list,
                                           groups_spe=spe_list,
                                           groups_acc=acc_list,
                                           groups_auc_prc=auc_prc_list,
                                           groups_recall=recall_list,
                                           groups_precison=precision_list,
                                           groups_f1=f1_list,
                                           groups_sse=SSE_score_list,
                                           groups_si=SI_score_list,
                                           groups_dbi=DBI_score_list,
                                           groups_ch=CH_score_list,
                                           groups_si1=SI_score_list1,
                                           groups_dbi1=DBI_score_list1,
                                           groups_ch1=CH_score_list1
                                           )
            print('Finish!!!!! save!!!!')
            writer = pd.ExcelWriter('results_finall/results_' + str(seq_i) + 'k' + str(args.n_clusters) + 'seed'+str(seed)+'.xlsx')
            pd.DataFrame(np.array(result_list).reshape([-1, 1])).to_excel(writer, sheet_name='cluster')
            writer.save()
