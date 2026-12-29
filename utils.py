from collections import deque

import torch
import os
import yaml
import dgl
import time
import pandas as pd
import numpy as np
import sampler_core
from fast_util.efficientGOP import *
from fast_util.helper import *

class OnlineFeatures:
    def __init__(self, count, width, kind):
        self.shape = (count, width)
        self.kind = kind

    def fetch(self, ids):
        from fast_util.id_features import generate_features

        ids = torch.as_tensor(ids)
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.long()
        return generate_features(ids.cuda(), self.shape[1], kind=self.kind)


def load_feat(d, rand_de=128, rand_dn=128, *, online_counts=None):
    node_feats = None
    if os.path.exists('DATA/{}/node_features.pt'.format(d)):
        node_feats = torch.load('DATA/{}/node_features.pt'.format(d))
        if node_feats.dtype == torch.bool:
            node_feats = node_feats.type(torch.float32)
    edge_feats = None
    if os.path.exists('DATA/{}/edge_features.pt'.format(d)):
        edge_feats = torch.load('DATA/{}/edge_features.pt'.format(d))
        if edge_feats.dtype == torch.bool:
            edge_feats = edge_feats.type(torch.float32)
    if online_counts is not None:
        node_count, edge_count = online_counts
        fixed_width = 172 if d in ('STACKOVERFLOW', 'BITCOIN', 'WIKITALK') else None
        if node_feats is None and rand_dn > 0:
            node_feats = OnlineFeatures(node_count, fixed_width or rand_dn, 'node')
        if edge_feats is None and rand_de > 0:
            edge_feats = OnlineFeatures(edge_count, fixed_width or rand_de, 'edge')
        return node_feats, edge_feats
    if rand_de > 0:
        if d == 'LASTFM':
            edge_feats = torch.randn(1293103, rand_de)
        elif d == 'MOOC':
            edge_feats = torch.randn(411749, rand_de)
        elif d == 'STACKOVERFLOW':
            edge_feats = torch.randn(63497049, 172)
        elif d == 'BITCOIN':
            edge_feats = torch.randn(122948162, 172)
        elif d == 'WIKITALK':
            edge_feats = torch.randn(7833140, 172)
        elif d == 'WIKIPEDIA':
            edge_feats = torch.randn(157474, rand_de)
        elif d == 'REDDIT':
            edge_feats = torch.randn(672447, rand_de)
    if rand_dn > 0:
        if d == 'LASTFM':
            node_feats = torch.randn(1980, rand_dn)
        elif d == 'MOOC':
            node_feats = torch.randn(7144, rand_dn)
        elif d == 'STACKOVERFLOW':
            node_feats = torch.randn(2601977, 172)
        elif d == 'BITCOIN':
            node_feats = torch.randn(24575383, 172)
        elif d == 'WIKITALK':
            node_feats = torch.randn(1140149, 172)
        elif d == 'WIKIPEDIA':
            node_feats = torch.randn(9228, rand_dn)
        elif d == 'REDDIT':
            node_feats = torch.randn(10985, rand_dn)
    return node_feats, edge_feats

def load_graph(d, *, include_edge_ids=True):
    csv_path = 'DATA/{}/edges.csv'.format(d)
    dtypes = {'src': np.int32, 'dst': np.int32, 'time': np.float32, 'ext_roll': np.int8}
    if include_edge_ids and 'Unnamed: 0' in pd.read_csv(csv_path, nrows=0).columns:
        # Some exports also have an extra unnamed CSV index. Keep the original edge ID.
        dtypes['Unnamed: 0'] = np.int32

    with pd.read_csv(csv_path, usecols=list(dtypes), dtype=dtypes, chunksize=1_000_000) as reader:
        chunks = deque(reader)
    nrows = sum(len(chunk) for chunk in chunks)
    columns = {name: np.empty(nrows, dtype=dtype) for name, dtype in dtypes.items()}
    offset = 0
    while chunks:
        chunk = chunks.popleft()
        end = offset + len(chunk)
        for name, values in columns.items():
            values[offset:end] = chunk[name].to_numpy(copy=False)
        offset = end
        del chunk
    df = pd.DataFrame(columns, copy=False)
    g = np.load('DATA/{}/ext_full.npz'.format(d))
    return g, df

def parse_config(f):
    conf = yaml.safe_load(open(f, 'r'))
    sample_param = conf['sampling'][0]
    memory_param = conf['memory'][0]
    gnn_param = conf['gnn'][0]
    train_param = conf['train'][0]
    return sample_param, memory_param, gnn_param, train_param

def sampled_array(block, name):
    getter = getattr(block, name)
    if getattr(sampler_core, 'has_readonly_block_views', False):
        return getter(copy=False)
    return getter()


def to_dgl_blocks(ret, hist, reverse=False, cuda=True, fused_attention=False):
    mfgs = list()
    for r in ret:
        if not reverse:
            rows = sampled_array(r, "row")
            b = dgl.create_block((sampled_array(r, "col"), rows), num_src_nodes=r.dim_in(), num_dst_nodes=r.dim_out())
            b.srcdata['ID'] = torch.from_numpy(sampled_array(r, "nodes"))
            b.edata['dt'] = torch.from_numpy(sampled_array(r, "dts"))[b.num_dst_nodes():]
            b.srcdata['ts'] = torch.from_numpy(sampled_array(r, "ts"))
        else:
            b = dgl.create_block((sampled_array(r, "row"), sampled_array(r, "col")), num_src_nodes=r.dim_out(), num_dst_nodes=r.dim_in())
            b.dstdata['ID'] = torch.from_numpy(sampled_array(r, "nodes"))
            b.edata['dt'] = torch.from_numpy(sampled_array(r, "dts"))[b.num_src_nodes():]
            b.dstdata['ts'] = torch.from_numpy(sampled_array(r, "ts"))
        b.edata['ID'] = torch.from_numpy(sampled_array(r, "eid"))
        if cuda:
            b = b.to('cuda:0')
        if not reverse:
            # The temporal sampler assigns a new source row to each sampled edge.
            b.tgat_unique_source_rows = True
        if fused_attention and not reverse:
            # Preserve empty destination rows while edge IDs remain in sampler order.
            degrees = np.bincount(rows, minlength=b.num_dst_nodes())
            indptr = np.empty(b.num_dst_nodes() + 1, dtype=np.int32)
            indptr[0] = 0
            np.cumsum(degrees, out=indptr[1:])
            b.tgat_indptr = torch.from_numpy(indptr).to(b.device)
        mfgs.append(b)
    mfgs = list(map(list, zip(*[iter(mfgs)] * hist)))
    mfgs.reverse()
    return mfgs

def mfgs_fetch(ret, mfgs, hist, layer, fetchCPU=False):
    sample_id_t=[]
    ctData = []
    for i in range(hist):
        sample_id_t.append([])
        ctData.append([])
        if fetchCPU:
            sample_id_t[i].append(torch.from_numpy(sampled_array(ret[(layer-1)*hist+i], "nodes")))
        else:
            sample_id_t[i].append(mfgs[0][0].srcdata['ID'])
        for idx in range(layer):
            lid = i+(idx)*hist
            if fetchCPU:
                sample_id_t[i].append(torch.from_numpy(sampled_array(ret[lid], "eid"))) # USE
            else:
                sample_id_t[i].append(mfgs[-1-idx][0].edata['ID']) # USE
            ctData[i].append(sampled_array(ret[lid], "uniE"))
            ctData[i].append(sampled_array(ret[lid], "invE"))
    return sample_id_t, ctData

def node_to_dgl_blocks(root_nodes, ts, cuda=True):
    mfgs = list()
    b = dgl.create_block(([],[]), num_src_nodes=root_nodes.shape[0], num_dst_nodes=root_nodes.shape[0])
    b.srcdata['ID'] = torch.from_numpy(root_nodes)
    b.srcdata['ts'] = torch.from_numpy(ts)
    if cuda:
        mfgs.insert(0, [b.to('cuda:0')])
    else:
        mfgs.insert(0, [b])
    return mfgs

def mfgs_to_cuda(mfgs):
    for mfg in mfgs:
        for i in range(len(mfg)):
            mfg[i] = mfg[i].to('cuda:0')
    return mfgs

def prepare_input(mfgs, node_feats, edge_feats, combine_first=False, pinned=False, nfeat_buffs=None, efeat_buffs=None, nids=None, eids=None):
    if combine_first:
        for i in range(len(mfgs[0])):
            if mfgs[0][i].num_src_nodes() > mfgs[0][i].num_dst_nodes():
                num_dst = mfgs[0][i].num_dst_nodes()
                ts = mfgs[0][i].srcdata['ts'][num_dst:]
                nid = mfgs[0][i].srcdata['ID'][num_dst:].float()
                nts = torch.stack([ts, nid], dim=1)

                unts, idx = torch.unique(nts, dim=0, return_inverse=True)
                uts = unts[:, 0]
                unid = unts[:, 1]
                # import pdb; pdb.set_trace()
                b = dgl.create_block((idx + num_dst, mfgs[0][i].edges()[1]), num_src_nodes=unts.shape[0] + num_dst, num_dst_nodes=num_dst, device=torch.device('cuda:0'))
                b.srcdata['ts'] = torch.cat([mfgs[0][i].srcdata['ts'][:num_dst], uts], dim=0)
                b.srcdata['ID'] = torch.cat([mfgs[0][i].srcdata['ID'][:num_dst], unid], dim=0)
                b.edata['dt'] = mfgs[0][i].edata['dt']
                b.edata['ID'] = mfgs[0][i].edata['ID']
                mfgs[0][i] = b
    t_idx = 0
    t_cuda = 0
    i = 0
    if node_feats is not None:
        for b in mfgs[0]:
            if isinstance(node_feats, OnlineFeatures):
                b.srcdata['h'] = node_feats.fetch(b.srcdata['ID'])
            elif pinned:
                if nids is not None:
                    idx = nids[i]
                else:
                    idx = b.srcdata['ID'].cpu().long()
                torch.index_select(node_feats, 0, idx, out=nfeat_buffs[i][:idx.shape[0]])
                b.srcdata['h'] = nfeat_buffs[i][:idx.shape[0]].cuda(non_blocking=True)
                i += 1
            else:
                t_s1 = time.time()
                # import pdb; pdb.set_trace()
                srch = node_feats[b.srcdata['ID'].long().to(node_feats.device)].float()
                # import pdb; pdb.set_trace()
                t_s2 = time.time()
                if srch.is_cuda:
                    b.srcdata['h'] = srch
                else:
                    b.srcdata['h'] = srch.cuda()
                t_cuda += time.time() - t_s2
                # import pdb; pdb.set_trace()
                t_idx += t_s2 - t_s1

    i = 0
    if edge_feats is not None:
        for mfg in mfgs:
            for b in mfg:
                if b.num_src_nodes() > b.num_dst_nodes():
                    if isinstance(edge_feats, OnlineFeatures):
                        b.edata['f'] = edge_feats.fetch(b.edata['ID'])
                    elif pinned:
                        if eids is not None:
                            idx = eids[i]
                        else:
                            idx = b.edata['ID'].cpu().long()
                        torch.index_select(edge_feats, 0, idx, out=efeat_buffs[i][:idx.shape[0]])
                        b.edata['f'] = efeat_buffs[i][:idx.shape[0]].cuda(non_blocking=True)
                        i += 1
                    else:
                        t_s1 = time.time()
                        srch = edge_feats[b.edata['ID'].long().to(edge_feats.device)].float()
                        t_s2 = time.time()
                        if edge_feats.device.type == 'cuda':
                            b.edata['f'] = srch
                        else:
                            b.edata['f'] = srch.cuda()
                        t_cuda += time.time() - t_s2
                        t_idx += t_s2 - t_s1

    return mfgs

def prepare_input_slim_cache(mfgs, dst_feats):
    t_idx = 0
    t_cuda = 0
    i = 0
    if dst_feats[0][0] is not None:
        for idx,b in enumerate(mfgs[0]):
            b.srcdata['h'] = dst_feats[idx][0]
    if dst_feats[0][1] is not None:
        for ij, mfg in enumerate(mfgs):
            for idx,b in enumerate(mfg):
                if b.num_src_nodes() > b.num_dst_nodes():
                    if ij == 0 and len(mfgs)==2:
                        b.edata['f'] = dst_feats[idx][2]
                    else:
                        b.edata['f'] = dst_feats[idx][1]
    return mfgs

def get_ids(mfgs, node_feats, edge_feats):
    nids = list()
    eids = list()
    if node_feats is not None:
        for b in mfgs[0]:
            nids.append(b.srcdata['ID'].long())
    if 'ID' in mfgs[0][0].edata:
        if edge_feats is not None:
            for mfg in mfgs:
                for b in mfg:
                    eids.append(b.edata['ID'].long())
    else:
        eids = None
    return nids, eids

def get_pinned_buffers(sample_param, batch_size, node_feats, edge_feats):
    pinned_nfeat_buffs = list()
    pinned_efeat_buffs = list()
    limit = int(batch_size * 3.3)
    if 'neighbor' in sample_param:
        for i in sample_param['neighbor']:
            limit *= i + 1
            if edge_feats is not None:
                for _ in range(sample_param['history']):
                    pinned_efeat_buffs.insert(0, torch.zeros((limit, edge_feats.shape[1]), pin_memory=True))
    if node_feats is not None:
        for _ in range(sample_param['history']):
            pinned_nfeat_buffs.insert(0, torch.zeros((limit, node_feats.shape[1]), pin_memory=True))
    return pinned_nfeat_buffs, pinned_efeat_buffs

