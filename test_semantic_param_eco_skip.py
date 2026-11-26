import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dataset_synapse import Synapse_dataset
from utils import test_single_image, test_single_volume
from networks.vit_seg_modeling_semantic_param_eco_skip import VisionTransformer as ViT_seg
from networks.vit_seg_modeling_semantic_param_eco_skip import CONFIGS as CONFIGS_ViT_seg

parser = argparse.ArgumentParser()
DEFAULT_VOLUME_PATH = '../data/Synapse/test_vol_h5'

parser.add_argument('--volume_path', type=str,
                    default=DEFAULT_VOLUME_PATH, help='root dir for validation volume data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=4, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default='./lists/lists_Synapse', help='list dir')
parser.add_argument('--test_split', type=str, default='', help='test split for 2D datasets')
parser.add_argument('--num_workers', type=int, default=1, help='dataloader worker number')

parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')

parser.add_argument('--n_skip', type=int, default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16', help='select one vit model')

parser.add_argument('--test_save_dir', type=str, default='./predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--vit_patches_size', type=int, default=16, help='vit_patches_size, default is 16')
parser.add_argument('--benchmark_speed', type=int, default=1, help='measure FPS during 2D dataset testing')
parser.add_argument('--benchmark_warmup', type=int, default=5, help='warmup steps for FPS measurement')
parser.add_argument('--benchmark_iters', type=int, default=100, help='max measured steps for FPS measurement')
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


def default_data_root():
    if os.name == 'nt':
        return 'E:/data'
    return '/data2/lxm/data'


def resolve_dataset_root(args, default_leaf):
    if args.volume_path != DEFAULT_VOLUME_PATH:
        return args.volume_path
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


def load_checkpoint_for_test(model, snapshot):
    state_dict = torch.load(snapshot)
    if state_dict and all(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)


def inference(args, model, test_save_path=None):
    if args.dataset == 'acdc':
        from datasets.dataset_acdc import ACDCDataset
        db_test = ACDCDataset(base_dir=args.volume_path, split=args.test_split)
    elif args.dataset == 'cvc':
        from datasets.dataset_cvc import CVCDataset, CVCResizeGenerator
        from torchvision import transforms
        db_test = CVCDataset(
            base_dir=args.volume_path,
            list_dir=args.list_dir,
            split=args.test_split,
            transform=transforms.Compose([CVCResizeGenerator(output_size=[args.img_size, args.img_size])]),
        )
    elif args.dataset == 'warwick':
        from datasets.dataset_warwick import WarwickDataset, WarwickResizeGenerator
        from torchvision import transforms
        db_test = WarwickDataset(
            base_dir=args.volume_path,
            list_dir=args.list_dir,
            split=args.test_split,
            transform=transforms.Compose([WarwickResizeGenerator(output_size=[args.img_size, args.img_size])]),
        )
    else:
        db_test = args.Dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=args.num_workers)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        z_spacing = args.z_spacing
        if 'z_spacing' in sampled_batch:
            z_spacing = float(sampled_batch['z_spacing'][0])
        if args.dataset in ('cvc', 'warwick'):
            metric_i = test_single_image(image, label, model, classes=args.num_classes,
                                         patch_size=[args.img_size, args.img_size])
        else:
            metric_i = test_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                          test_save_path=test_save_path, case=case_name, z_spacing=z_spacing)
        metric_list += np.array(metric_i)
        logging.info('idx %d case %s mean_dice %f mean_hd95 %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1]))
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        logging.info('Mean class %d mean_dice %f mean_hd95 %f' % (i, metric_list[i-1][0], metric_list[i-1][1]))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    return "Testing Finished!"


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
    enabled_attention_replacements = sum([
        args.use_semantic_param_mamba_2d,
        args.use_equal_param_semantic_param_mamba_2d,
    ])
    if enabled_attention_replacements > 1:
        raise ValueError("Use only one attention replacement variant at a time.")

    dataset_config = {
        'synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': resolve_dataset_root(args, 'Synapse/test_vol_h5'),
            'list_dir': './lists/lists_Synapse',
            'num_classes': 9,
            'z_spacing': 1,
        },
        'acdc': {
            'Dataset': None,
            'volume_path': resolve_dataset_root(args, 'ACDC'),
            'list_dir': '',
            'num_classes': 4,
            'z_spacing': 1,
            'test_split': 'test',
        },
        'cvc': {
            'Dataset': None,
            'volume_path': resolve_dataset_root(args, 'CVC'),
            'list_dir': './lists/lists_CVC',
            'num_classes': 2,
            'z_spacing': 1,
            'test_split': 'test',
        },
        'warwick': {
            'Dataset': None,
            'volume_path': resolve_dataset_root(args, 'Warwick_QU_Dataset'),
            'list_dir': './lists/lists_Warwick',
            'num_classes': 2,
            'z_spacing': 1,
            'test_split': 'test',
        },
    }
    dataset_name = normalize_dataset_name(args.dataset)
    if dataset_name not in dataset_config:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Use Synapse, ACDC, CVC, or Warwick.")
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.volume_path = dataset_config[dataset_name]['volume_path']
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.dataset = dataset_name
    if not args.test_split:
        args.test_split = dataset_config[dataset_name].get('test_split', 'test')
    args.is_pretrain = True

    # name the same snapshot defined in train script!
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "./model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path
    snapshot_path = append_semantic_param_mamba_2d_suffix(snapshot_path, args)
    snapshot_path = append_equal_param_semantic_param_mamba_2d_suffix(snapshot_path, args)
    snapshot_path = append_eco_skip_suffix(snapshot_path, args)

    config_vit = CONFIGS_ViT_seg[args.vit_name]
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
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find('R50') !=-1:
        config_vit.patches.grid = (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))
    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()

    snapshot = os.path.join(snapshot_path, 'best_model.pth')
    if not os.path.exists(snapshot): snapshot = snapshot.replace('best_model', 'epoch_'+str(args.max_epochs-1))
    load_checkpoint_for_test(net, snapshot)
    snapshot_name = os.path.basename(snapshot_path)

    log_folder = './test_log/test_log_' + args.exp
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=log_folder + '/'+snapshot_name+".txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)
    total_params, trainable_params = count_parameters(net)
    logging.info('Params: total %.3fM trainable %.3fM' % (total_params / 1e6, trainable_params / 1e6))

    if args.is_savenii:
        args.test_save_dir = './predictions'
        test_save_path = os.path.join(args.test_save_dir, args.exp, snapshot_name, args.test_split)
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    inference(args, net, test_save_path)
