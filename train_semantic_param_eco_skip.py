import argparse
import logging
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.vit_seg_modeling_semantic_param_eco_skip import VisionTransformer as ViT_seg
from networks.vit_seg_modeling_semantic_param_eco_skip import CONFIGS as CONFIGS_ViT_seg
from trainer import trainer_acdc, trainer_cvc, trainer_synapse, trainer_warwick

DEFAULT_ROOT_PATH = '../data/Synapse/train_npz'

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=DEFAULT_ROOT_PATH, help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default='./lists/lists_Synapse', help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=24, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--num_workers', type=int, default=8, help='dataloader worker number')
parser.add_argument('--val_split', type=str, default='', help='validation split for 2D datasets')
parser.add_argument('--eval_interval', type=int, default=50, help='validation interval in epochs for 2D datasets')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--n_skip', type=int,
                    default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')
parser.add_argument('--pretrained_path', type=str, default=os.environ.get('PRETRAINED_PATH', ''),
                    help='override ViT pretrained .npz path')
parser.add_argument('--use_semantic_param_mamba_2d', action='store_true',
                    help='replace late ViT attention blocks with semantic B/C-parameter modulated Mamba2D')
parser.add_argument('--use_equal_param_semantic_param_mamba_2d', action='store_true',
                    help='replace late ViT attention blocks with attention-budget SemanticParamMamba2D')
parser.add_argument('--use_eco_skip', action='store_true',
                    help='use ECM-supervised Eco-Skip on selected CNN-to-decoder skip features')
parser.add_argument('--semantic_mamba_start_layer', type=int, default=8,
                    help='first transformer layer index using SemanticMamba')
parser.add_argument('--semantic_tokens', type=int, default=16,
                    help='number of learnable semantic prototypes')
parser.add_argument('--semantic_mamba_d_state', type=int, default=16,
                    help='Mamba state size in SemanticMamba')
parser.add_argument('--semantic_mamba_d_conv', type=int, default=4,
                    help='Mamba local convolution width in SemanticMamba')
parser.add_argument('--semantic_mamba_expand', type=int, default=2,
                    help='Mamba expansion ratio in SemanticMamba')
parser.add_argument('--semantic_temperature', type=float, default=1.0,
                    help='softmax temperature for semantic prototype assignment')
parser.add_argument('--semantic_param_mod', type=str, default='bc', choices=['bc'],
                    help='selective SSM parameters modulated by semantic prototypes')
parser.add_argument('--semantic_param_alpha', type=float, default=0.05,
                    help='initial strength for semantic B/C parameter modulation')
parser.add_argument('--equal_param_mamba_inner_dim', type=int, default=947,
                    help='Mamba inner dimension for attention-budget SemanticParamMamba2D')
parser.add_argument('--eco_skip_blocks', type=str, default='0',
                    help='decoder skip block indices using ECM-supervised Eco-Skip')
parser.add_argument('--eco_skip_proj_dim', type=int, default=64,
                    help='projection dimension for Eco-Skip Q/K/V')
parser.add_argument('--eco_skip_heads', type=int, default=4,
                    help='number of attention heads in Eco-Skip')
parser.add_argument('--eco_relation_weight', type=float, default=0.05,
                    help='weight of ECM relation supervision loss')
parser.add_argument('--eco_skip_gamma_init', type=float, default=0.0,
                    help='initial residual strength for Eco-Skip fusion')
parser.add_argument('--eco_skip_gamma_max', type=float, default=0.1,
                    help='maximum residual strength for Eco-Skip fusion')
parser.add_argument('--eco_foreground_only', type=int, default=1,
                    help='supervise relation loss only on foreground query pixels')
parser.add_argument('--eco_skip_max_tokens', type=int, default=512,
                    help='maximum attention tokens per Eco-Skip stage; larger stages are pooled for attention')
args = parser.parse_args()
if args.use_eco_skip:
    args.use_skip_csd = True


def default_data_root():
    if os.name == 'nt':
        return 'E:/data'
    return '/data2/lxm/data'


def resolve_dataset_root(args, default_leaf):
    if args.root_path != DEFAULT_ROOT_PATH:
        return args.root_path
    data_root = os.environ.get('DATA_ROOT', '').strip()
    if data_root:
        return os.path.join(data_root, default_leaf)
    return os.path.join(default_data_root(), default_leaf)


def normalize_dataset_name(name):
    name = str(name).lower().replace('_', '-')
    if name == 'synapse':
        return 'synapse'
    if name == 'acdc':
        return 'acdc'
    if name in ('cvc', 'cvc-clinicdb', 'clinicdb'):
        return 'cvc'
    if name in ('warwick', 'warwick-qu', 'glas'):
        return 'warwick'
    return name


def append_semantic_param_mamba_2d_suffix(snapshot_path, args):
    if not args.use_semantic_param_mamba_2d:
        return snapshot_path
    suffix = '_semparammamba2d_{}_a{}_start{}_tok{}_ds{}_dc{}_ex{}'.format(
        args.semantic_param_mod,
        str(args.semantic_param_alpha).replace('.', 'p'),
        args.semantic_mamba_start_layer,
        args.semantic_tokens,
        args.semantic_mamba_d_state,
        args.semantic_mamba_d_conv,
        args.semantic_mamba_expand,
    )
    return snapshot_path + suffix


def append_equal_param_semantic_param_mamba_2d_suffix(snapshot_path, args):
    if not args.use_equal_param_semantic_param_mamba_2d:
        return snapshot_path
    suffix = '_eqsemparammamba2d_{}_a{}_start{}_tok{}_ds{}_dc{}_inner{}'.format(
        args.semantic_param_mod,
        str(args.semantic_param_alpha).replace('.', 'p'),
        args.semantic_mamba_start_layer,
        args.semantic_tokens,
        args.semantic_mamba_d_state,
        args.semantic_mamba_d_conv,
        args.equal_param_mamba_inner_dim,
    )
    return snapshot_path + suffix


def append_eco_skip_suffix(snapshot_path, args):
    if not args.use_eco_skip:
        return snapshot_path
    suffix = '_ecmskip_b{}_p{}_h{}_rw{}_gmax{}_fg{}_mt{}'.format(
        str(args.eco_skip_blocks).replace(',', 'x'),
        args.eco_skip_proj_dim,
        args.eco_skip_heads,
        str(args.eco_relation_weight).replace('.', 'p'),
        str(args.eco_skip_gamma_max).replace('.', 'p'),
        int(args.eco_foreground_only),
        args.eco_skip_max_tokens,
    )
    return snapshot_path + suffix


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dataset_name = normalize_dataset_name(args.dataset)
    enabled_attention_replacements = sum([
        args.use_semantic_param_mamba_2d,
        args.use_equal_param_semantic_param_mamba_2d,
    ])
    if enabled_attention_replacements > 1:
        raise ValueError("Use only one attention replacement variant at a time.")
    dataset_config = {
        'synapse': {
            'root_path': resolve_dataset_root(args, 'Synapse/train_npz'),
            'list_dir': './lists/lists_Synapse',
            'num_classes': 9,
        },
        'acdc': {
            'root_path': resolve_dataset_root(args, 'ACDC'),
            'list_dir': '',
            'num_classes': 4,
            'train_split': 'train',
            'test_split': 'test',
        },
        'cvc': {
            'root_path': resolve_dataset_root(args, 'CVC'),
            'list_dir': './lists/lists_CVC',
            'num_classes': 2,
            'train_split': 'train',
            'test_split': 'test',
        },
        'warwick': {
            'root_path': resolve_dataset_root(args, 'Warwick_QU_Dataset'),
            'list_dir': './lists/lists_Warwick',
            'num_classes': 2,
            'train_split': 'train',
            'test_split': 'test',
        },
    }
    if dataset_name not in dataset_config:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Use Synapse, ACDC, CVC, or Warwick.")
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.dataset = dataset_name
    args.train_split = dataset_config[dataset_name].get('train_split', 'train')
    args.test_split = dataset_config[dataset_name].get('test_split', 'test')
    if not args.val_split:
        args.val_split = dataset_config[dataset_name].get('val_split', '')
    args.is_pretrain = True
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "./model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    snapshot_path = snapshot_path+'_'+str(args.max_iterations)[0:2]+'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path
    snapshot_path = append_semantic_param_mamba_2d_suffix(snapshot_path, args)
    snapshot_path = append_equal_param_semantic_param_mamba_2d_suffix(snapshot_path, args)
    snapshot_path = append_eco_skip_suffix(snapshot_path, args)

    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    if args.pretrained_path:
        config_vit.pretrained_path = args.pretrained_path
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.use_semantic_param_mamba_2d = args.use_semantic_param_mamba_2d
    config_vit.use_equal_param_semantic_param_mamba_2d = args.use_equal_param_semantic_param_mamba_2d
    config_vit.use_eco_skip = args.use_eco_skip
    config_vit.semantic_mamba_start_layer = args.semantic_mamba_start_layer
    config_vit.semantic_tokens = args.semantic_tokens
    config_vit.semantic_mamba_d_state = args.semantic_mamba_d_state
    config_vit.semantic_mamba_d_conv = args.semantic_mamba_d_conv
    config_vit.semantic_mamba_expand = args.semantic_mamba_expand
    config_vit.semantic_temperature = args.semantic_temperature
    config_vit.semantic_param_mod = args.semantic_param_mod
    config_vit.semantic_param_alpha = args.semantic_param_alpha
    config_vit.equal_param_mamba_inner_dim = args.equal_param_mamba_inner_dim
    config_vit.eco_skip_blocks = args.eco_skip_blocks
    config_vit.eco_skip_proj_dim = args.eco_skip_proj_dim
    config_vit.eco_skip_heads = args.eco_skip_heads
    config_vit.eco_relation_weight = args.eco_relation_weight
    config_vit.eco_skip_gamma_init = args.eco_skip_gamma_init
    config_vit.eco_skip_gamma_max = args.eco_skip_gamma_max
    config_vit.eco_foreground_only = bool(args.eco_foreground_only)
    config_vit.eco_skip_max_tokens = args.eco_skip_max_tokens
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()
    net.load_from(weights=np.load(config_vit.pretrained_path))
    total_params, trainable_params = count_parameters(net)
    print('Params: total %.3fM trainable %.3fM' % (total_params / 1e6, trainable_params / 1e6))

    args.use_skip_csd = args.use_eco_skip
    trainer = {'synapse': trainer_synapse, 'acdc': trainer_acdc, 'cvc': trainer_cvc, 'warwick': trainer_warwick}
    trainer[dataset_name](args, net, snapshot_path)
