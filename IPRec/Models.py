import os
import numpy as np
from time import time
import pickle
import scipy.sparse as sp
from scipy.sparse import csr_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import copy

from utility.parser import parse_args
from utility.norm import build_sim, build_knn_normalized_graph
args = parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class dBMaskedAutoencoder(nn.Module):
    """
    dB-inspired Masked Autoencoder for multimodal features
    Adapts dB's teacher-student distillation for LLM's multimodal features
    """
    def __init__(self, feature_dim, mask_ratio=0.15, teacher_momentum=0.999, norm_feature_loss=True):
        super(dBMaskedAutoencoder, self).__init__()
        self.feature_dim = feature_dim
        self.mask_ratio = mask_ratio
        self.teacher_momentum = teacher_momentum
        self.norm_feature_loss = norm_feature_loss
        
        # Student encoder (main model)
        self.student_encoder = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
        # Decoder for reconstruction
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim),
        )
        
        # Teacher encoder (EMA of student)
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        
        # Freeze teacher initially
        for param in self.teacher_encoder.parameters():
            param.requires_grad = False
            
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, feature_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
    def update_teacher(self):
        """Update teacher with momentum from student (EMA)"""
        with torch.no_grad():
            for teacher_param, student_param in zip(self.teacher_encoder.parameters(), 
                                                  self.student_encoder.parameters()):
                teacher_param.data = teacher_param.data * self.teacher_momentum + \
                                   student_param.data * (1 - self.teacher_momentum)
    
    def random_masking(self, x, mask_ratio):
        """
        Random masking following dB approach
        x: [N, D], feature
        """
        N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))
        
        noise = torch.rand(N, device=x.device)  # noise in [0, 1]
        
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=0)
        ids_restore = torch.argsort(ids_shuffle, dim=0)
        
        # keep the first subset
        ids_keep = ids_shuffle[:len_keep]
        x_masked = x[ids_keep]
        
        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones(N, device=x.device)
        mask[:len_keep] = 0
        # unshuffle to get the binary mask
        mask = mask[ids_restore]
        
        return x_masked, mask, ids_restore, ids_keep
    
    def forward_teacher(self, x):
        """Teacher forward pass (no gradient)"""
        with torch.no_grad():
            return self.teacher_encoder(x)
    
    def forward_student(self, x, mask, ids_restore, ids_keep):
        """Student forward pass with masked input"""
        N, D = x.shape
        
        # Apply masking: replace masked positions with mask token
        x_masked = x.clone()
        x_masked[mask.bool()] = self.mask_token.expand_as(x_masked[mask.bool()])
        
        # Encode
        encoded = self.student_encoder(x_masked)
        
        return encoded
    
    def forward_loss(self, target, pred, mask):
        """
        Compute reconstruction loss following dB
        target: [N, D]
        pred: [N, D] 
        mask: [N], 0 is keep, 1 is remove
        """
        if self.norm_feature_loss:
            # Normalize target features as in dB
            mean_target = target.mean(dim=-1, keepdim=True)
            var_target = target.var(dim=-1, keepdim=True)
            target = (target - mean_target) / (var_target + 1e-6).sqrt()
        
        # Compute loss only on masked positions
        loss = F.smooth_l1_loss(pred, target, reduction='none')
        loss = loss.mean(dim=-1)  # [N]
        
        # Only compute loss on masked positions
        loss = (loss * mask).sum() / (mask.sum() + 1e-6)
        
        return loss
    
    def forward(self, x, training=True):
        """
        Forward pass implementing dB's masked autoencoding
        x: [N, D] input features
        """
        if not training:
            # During inference, just encode without masking
            return self.student_encoder(x), 0.0, 0.0
        
        # Generate teacher target (no gradient)
        teacher_target = self.forward_teacher(x)
        
        # Random masking
        x_masked, mask, ids_restore, ids_keep = self.random_masking(x, self.mask_ratio)
        
        # Student encoding
        student_encoded = self.forward_student(x, mask, ids_restore, ids_keep)
        
        # Reconstruction
        reconstructed = self.decoder(student_encoded)
        
        # Compute losses
        reconstruction_loss = self.forward_loss(teacher_target.detach(), reconstructed, mask)
        
        # Distillation loss (between student and teacher on visible patches)
        visible_mask = 1 - mask  # 1 is keep, 0 is remove
        if visible_mask.sum() > 0:
            student_visible = student_encoded[visible_mask.bool()]
            teacher_visible = teacher_target[visible_mask.bool()]
            distillation_loss = F.mse_loss(student_visible, teacher_visible.detach())
        else:
            distillation_loss = torch.tensor(0.0, device=x.device)
        
        return student_encoded, reconstruction_loss, distillation_loss


class ELiteEnhancer(nn.Module):
    """
    Enhanced E Lite with dB masked autoencoding
    """
    def __init__(self, embed_size, n_items, use_db=True):
        super(ELiteEnhancer, self).__init__()
        self.embed_size = embed_size
        self.n_items = n_items
        self.use_db = use_db
        
        # Original E Lite components
        self.item_interaction_weights = nn.Embedding(n_items, 4)
        nn.init.constant_(self.item_interaction_weights.weight, 0.25)
        
        self.image_refine = nn.Linear(embed_size, embed_size, bias=False)
        self.text_refine = nn.Linear(embed_size, embed_size, bias=False)
        
        nn.init.eye_(self.image_refine.weight)
        nn.init.eye_(self.text_refine.weight)
        
        # dB masked autoencoders
        if self.use_db:
            self.image_mae = dBMaskedAutoencoder(
                feature_dim=embed_size,
                mask_ratio=getattr(args, 'mask_ratio', 0.15),
                teacher_momentum=getattr(args, 'teacher_momentum', 0.999),
                norm_feature_loss=getattr(args, 'norm_feature_loss', True)
            )
            self.text_mae = dBMaskedAutoencoder(
                feature_dim=embed_size,
                mask_ratio=getattr(args, 'mask_ratio', 0.15),
                teacher_momentum=getattr(args, 'teacher_momentum', 0.999),
                norm_feature_loss=getattr(args, 'norm_feature_loss', True)
            )

    def forward(self, image_feats, text_feats, item_indices=None, training=True):
        """
        Apply E Lite enhancement with dB masked autoencoding
        """
        if item_indices is None:
            device = next(self.parameters()).device
            item_indices = torch.arange(self.n_items).to(device)
        
        # Get item-specific interaction weights
        interaction_weights = self.item_interaction_weights(item_indices)
        interaction_weights = F.softmax(interaction_weights, dim=-1)
        
        # Apply dB masked autoencoding if enabled
        if self.use_db and training:
            # Update teacher networks
            self.image_mae.update_teacher()
            self.text_mae.update_teacher()
            
            # Apply masked autoencoding
            enhanced_image, img_recon_loss, img_distill_loss = self.image_mae(image_feats, training=training)
            enhanced_text, txt_recon_loss, txt_distill_loss = self.text_mae(text_feats, training=training)
            
            # Store losses for later use
            self.reconstruction_loss = img_recon_loss + txt_recon_loss
            self.distillation_loss = img_distill_loss + txt_distill_loss
        else:
            # During inference or when dB is disabled
            enhanced_image = image_feats
            enhanced_text = text_feats
            self.reconstruction_loss = 0.0
            self.distillation_loss = 0.0
        
        # Apply original E Lite refinement
        refined_image = self.image_refine(enhanced_image)
        refined_text = self.text_refine(enhanced_text)
        
        # Item-specific feature combination
        w1, w2, w3, w4 = interaction_weights[:, 0:1], interaction_weights[:, 1:2], interaction_weights[:, 2:3], interaction_weights[:, 3:4]
        
        final_image = (w1 * enhanced_image + w2 * refined_image + 
                      w3 * enhanced_text * 0.1 +
                      w4 * refined_text * 0.1)
        
        final_text = (w1 * enhanced_text + w2 * refined_text + 
                     w3 * enhanced_image * 0.1 +
                     w4 * refined_image * 0.1)
        
        return final_image, final_text


class MM_Model_E_Lite_dB(nn.Module):
    """
    MM_Model with E Lite enhancement and dB masked autoencoding
    """
    def __init__(self, n_users, n_items, embedding_dim, weight_size, dropout_list, image_feats, text_feats, user_init_embedding, item_attribute_dict):

        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.weight_size = weight_size
        self.n_ui_layers = len(self.weight_size)
        self.weight_size = [self.embedding_dim] + self.weight_size

        # Original MM_Model components (unchanged)
        self.image_trans = nn.Linear(image_feats.shape[1], args.embed_size)
        self.text_trans = nn.Linear(text_feats.shape[1], args.embed_size)
        self.user_trans = nn.Linear(user_init_embedding.shape[1], args.embed_size)  
        self.item_trans = nn.Linear(item_attribute_dict['title'].shape[1], args.embed_size)  
        nn.init.xavier_uniform_(self.image_trans.weight)
        nn.init.xavier_uniform_(self.text_trans.weight)   
        nn.init.xavier_uniform_(self.user_trans.weight)
        nn.init.xavier_uniform_(self.item_trans.weight)

        self.user_id_embedding = nn.Embedding(n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_id_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)
        # Handle device gracefully (CPU/CUDA)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.image_feats = torch.tensor(image_feats).float().to(device)
        self.text_feats = torch.tensor(text_feats).float().to(device)
        self.user_feats = torch.tensor(user_init_embedding).float().to(device)
        self.item_feats = {}
        for key in item_attribute_dict.keys():                                   
            self.item_feats[key] = torch.tensor(item_attribute_dict[key]).float().to(device) 

        self.softmax = nn.Softmax(dim=-1)
        self.act = nn.Sigmoid()  
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=args.drop_rate)
        self.batch_norm = nn.BatchNorm1d(args.embed_size)
        self.tau = 0.5

        # Enhanced E Lite with dB
        self.use_enhancement = getattr(args, 'use_enhanced_gnn', False)
        self.use_db = getattr(args, 'use_db', True)
        if self.use_enhancement:
            self.e_enhancer = ELiteEnhancer(args.embed_size, n_items, use_db=self.use_db)

    def mm(self, x, y):
        if args.sparse:
            # Convert scipy sparse matrix to PyTorch sparse tensor if needed
            if hasattr(x, 'tocoo'):  # scipy sparse matrix
                x_coo = x.tocoo()
                indices = torch.from_numpy(np.vstack((x_coo.row, x_coo.col))).long()
                values = torch.from_numpy(x_coo.data).float()
                x = torch.sparse.FloatTensor(indices, values, x_coo.shape).to(y.device)
            return torch.sparse.mm(x, y)
        else:
            return torch.mm(x, y)
    
    def sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def batched_contrastive_loss(self, z1, z2, batch_size=4096):
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  
            between_sim = f(self.sim(z1[mask], z2))  

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))
                   
        loss_vec = torch.cat(losses)
        return loss_vec.mean()

    def csr_norm(self, csr_mat, mean_flag=False):
        rowsum = np.array(csr_mat.sum(1))
        rowsum = np.power(rowsum+1e-8, -0.5).flatten()
        rowsum[np.isinf(rowsum)] = 0.
        rowsum_diag = sp.diags(rowsum)

        colsum = np.array(csr_mat.sum(0))
        colsum = np.power(colsum+1e-8, -0.5).flatten()
        colsum[np.isinf(colsum)] = 0.
        colsum_diag = sp.diags(colsum)

        if mean_flag == False:
            return rowsum_diag*csr_mat*colsum_diag
        else:
            return rowsum_diag*csr_mat

    def matrix_to_tensor(self, cur_matrix):
        if type(cur_matrix) != sp.coo_matrix:
            cur_matrix = cur_matrix.tocoo()
        indices = torch.from_numpy(np.vstack((cur_matrix.row, cur_matrix.col)).astype(np.int64))
        values = torch.from_numpy(cur_matrix.data)
        shape = torch.Size(cur_matrix.shape)

        return torch.sparse.FloatTensor(indices, values, shape).to(torch.float32).cuda()

    def para_dict_to_tenser(self, para_dict):  
        tensors = []
        for beh in para_dict.keys():
            tensors.append(para_dict[beh])
        tensors = torch.stack(tensors, dim=0)
        return tensors

    def forward(self, ui_graph, iu_graph, image_ui_graph, image_iu_graph, text_ui_graph, text_iu_graph):

        # Original feature mask logic (unchanged)
        i_mask_nodes, u_mask_nodes = None, None
        if args.mask:
            i_perm = torch.randperm(self.n_items)
            i_num_mask_nodes = int(args.mask_rate * self.n_items)
            i_mask_nodes = i_perm[: i_num_mask_nodes]
            for key in self.item_feats.keys():
                self.item_feats[key][i_mask_nodes] = self.item_feats[key].mean(0)

        u_perm = torch.randperm(self.n_users)
        u_num_mask_nodes = int(args.mask_rate * self.n_users)
        u_mask_nodes = u_perm[: u_num_mask_nodes]
        self.user_feats[u_mask_nodes] = self.user_feats.mean(0) 

        # Feature transformation (unchanged)
        image_feats = self.dropout(self.image_trans(self.image_feats))
        text_feats = self.dropout(self.text_trans(self.text_feats))
        user_feats = self.dropout(self.user_trans(self.user_feats.to(torch.float32)))
        item_feats = {}
        for key in self.item_feats.keys():
            item_feats[key] = self.dropout(self.item_trans(self.item_feats[key]))

        # E Lite Enhancement with dB
        if self.use_enhancement:
            try:
                enhanced_image_feats, enhanced_text_feats = self.e_enhancer(
                    image_feats, text_feats, training=self.training)
                image_feats = enhanced_image_feats
                text_feats = enhanced_text_feats
            except Exception as e:
                print(f"E Lite dB enhancement failed: {e}")

        # Rest of the forward pass (unchanged from original)
        for i in range(args.layers):
            image_user_feats = self.mm(ui_graph, image_feats)
            image_item_feats = self.mm(iu_graph, image_user_feats)

            text_user_feats = self.mm(ui_graph, text_feats)
            text_item_feats = self.mm(iu_graph, text_user_feats)

        # aug item attribute
        user_feat_from_item = {}
        for key in self.item_feats.keys():
            user_feat_from_item[key] = self.mm(ui_graph, item_feats[key])
            item_feats[key] = self.mm(iu_graph, user_feat_from_item[key])

        # aug user profile
        item_prof_feat = self.mm(iu_graph, user_feats)
        user_prof_feat = self.mm(ui_graph,  item_prof_feat)

        u_g_embeddings = self.user_id_embedding.weight
        i_g_embeddings = self.item_id_embedding.weight             

        user_emb_list = [u_g_embeddings]
        item_emb_list = [i_g_embeddings]
        for i in range(self.n_ui_layers):    
            if i == (self.n_ui_layers-1):
                u_g_embeddings = self.softmax( self.mm(ui_graph, i_g_embeddings) ) 
                i_g_embeddings = self.softmax( self.mm(iu_graph, u_g_embeddings) )
            else:
                u_g_embeddings = self.mm(ui_graph, i_g_embeddings) 
                i_g_embeddings = self.mm(iu_graph, u_g_embeddings) 

            user_emb_list.append(u_g_embeddings)
            item_emb_list.append(i_g_embeddings)

        u_g_embeddings = torch.mean(torch.stack(user_emb_list), dim=0)
        i_g_embeddings = torch.mean(torch.stack(item_emb_list), dim=0) 

        u_g_embeddings = u_g_embeddings + args.model_cat_rate*F.normalize(image_user_feats, p=2, dim=1) + args.model_cat_rate*F.normalize(text_user_feats, p=2, dim=1)
        i_g_embeddings = i_g_embeddings + args.model_cat_rate*F.normalize(image_item_feats, p=2, dim=1) + args.model_cat_rate*F.normalize(text_item_feats, p=2, dim=1)
        
        # profile
        u_g_embeddings += args.user_cat_rate*F.normalize(user_prof_feat, p=2, dim=1)
        i_g_embeddings += args.user_cat_rate*F.normalize(item_prof_feat, p=2, dim=1)

        # attribute 
        for key in self.item_feats.keys():
            u_g_embeddings += args.item_cat_rate*F.normalize(user_feat_from_item[key], p=2, dim=1)
            i_g_embeddings += args.item_cat_rate*F.normalize(item_feats[key], p=2, dim=1) 

        return u_g_embeddings, i_g_embeddings, image_item_feats, text_item_feats, image_user_feats, text_user_feats, user_feats, item_feats, user_prof_feat, item_prof_feat, user_feat_from_item, item_feats, i_mask_nodes, u_mask_nodes

    def get_db_losses(self):
        """Get dB reconstruction and distillation losses"""
        if self.use_enhancement and hasattr(self.e_enhancer, 'reconstruction_loss'):
            return self.e_enhancer.reconstruction_loss, self.e_enhancer.distillation_loss
        return 0.0, 0.0


class Decoder(nn.Module):
    """Original Decoder (unchanged for compatibility)"""
    def __init__(self, feat_size):
        super(Decoder, self).__init__()
        self.feat_size=feat_size

        self.u_net = nn.Sequential(
            nn.Linear(args.embed_size, int(self.feat_size)),
            nn.LeakyReLU(True),
        )

        self.i_net = nn.Sequential(
            nn.Linear(args.embed_size, int(self.feat_size)),
            nn.LeakyReLU(True),
        )

    def forward(self, u, i):
        u_output = self.u_net(u.float())  
        tensor_list = []
        for index,value in enumerate(i.keys()):  
            tensor_list.append(i[value]) 
        i_tensor = torch.stack(tensor_list)
        i_output = self.i_net(i_tensor.float())  
        return u_output, i_output
