import argparse
import datetime
import os
import random
import sys
import uuid

import numpy as np
import torch
import wandb

sys.path.append('.')

from data_provider.m4 import M4Meta
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from utils.m4_summary import M4Summary


torch.set_num_threads(4)

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(RUN_DIR)
CLOUD_GPT2_PATH = '/root/autodl-tmp/FSCA_Plus/local_gpt2'
DEFAULT_GPT2_CANDIDATES = (
    CLOUD_GPT2_PATH,
    os.path.join(WORKSPACE_DIR, 'gpt2', 'local_gpt2'),
    os.path.join(WORKSPACE_DIR, 'local_gpt2'),
    os.path.join(RUN_DIR, 'local_gpt2'),
)


def default_gpt2_path():
    for candidate in DEFAULT_GPT2_CANDIDATES:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(DEFAULT_GPT2_CANDIDATES[0])


def resolve_gpt2_path(path):
    expanded_path = os.path.expandvars(os.path.expanduser(path))
    if expanded_path in {'gpt2', 'openai-community/gpt2'}:
        local_default = default_gpt2_path()
        if os.path.isdir(local_default):
            return local_default

    if os.path.isabs(expanded_path):
        candidates = [expanded_path]
    else:
        candidates = [
            os.path.join(RUN_DIR, expanded_path),
            os.path.join(WORKSPACE_DIR, expanded_path),
            expanded_path,
        ]

    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return path


def build_parser():
    parser = argparse.ArgumentParser(
        description='FSCA short-term forecasting on M4',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Task and data.
    parser.add_argument('--task_name', type=str, default='short_term_forecast',
                        choices=['short_term_forecast'])
    parser.add_argument('--is_training', type=int, default=1, choices=[0, 1])
    parser.add_argument('--model', type=str, default='LDMPG-Net',
                        choices=['FSCA', 'LDMPG-Net', 'GPT4TS'])
    parser.add_argument('--data', type=str, default='m4', choices=['m4'])
    parser.add_argument('--root_path', type=str, default='./datasets/m4')
    parser.add_argument('--data_path', type=str, default='')
    parser.add_argument('--features', type=str, default='M', choices=['M', 'S', 'MS'])
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly',
                        choices=M4Meta.seasonal_patterns + ['Others'])
    parser.add_argument('--checkpoints', type=str, default='./checkpoints')
    parser.add_argument('--results_path', type=str, default='./m4_results')
    parser.add_argument('--test_results_path', type=str, default='./test_results')
    parser.add_argument('--shared_results_path', type=str, default='',
                        help='Optional directory receiving a second copy of each forecast CSV.')
    parser.add_argument('--aggregate_only', type=int, default=0, choices=[0, 1],
                        help='Only aggregate existing Weekly/Daily/Hourly forecasts as Others.')
    parser.add_argument('--aggregate_results_path', type=str, default='',
                        help='Directory containing forecast CSVs for --aggregate_only.')
    parser.add_argument('--checkpoint_path', type=str, default='',
                        help='Checkpoint file used when --is_training=0.')

    # M4 determines these lengths from seasonal_patterns. They remain CLI
    # options so the resolved values are visible in argparse/help output.
    parser.add_argument('--seq_len', type=int, default=36)
    parser.add_argument('--label_len', type=int, default=18)
    parser.add_argument('--pred_len', type=int, default=18)

    # Model.
    parser.add_argument('--enc_in', type=int, default=1)
    parser.add_argument('--dec_in', type=int, default=1)
    parser.add_argument('--c_out', type=int, default=1)
    parser.add_argument('--d_model', type=int, default=768)
    parser.add_argument('--d_ff', type=int, default=336)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=3)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--in_dropout', type=float, default=0.0)
    parser.add_argument('--out_dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--output_attention', action='store_true')
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--num_kernels', type=int, default=6)
    parser.add_argument('--distil', action='store_false', default=True)

    # FSCA/GPT.
    parser.add_argument('--is_gpt', type=int, default=1, choices=[0, 1])
    parser.add_argument('--pretrain', type=int, default=1, choices=[0, 1])
    parser.add_argument('--freeze', type=int, default=1, choices=[0, 1])
    parser.add_argument('--gpt2_path', type=str, default=default_gpt2_path())
    parser.add_argument('--layer_index', type=str, default='4*0*0',
                        help='GPT layers*fine GNN layers*coarse GNN layers.')
    parser.add_argument('--patch_size_stride', type=str, default='4 2',
                        help='Two integers: patch size and stride.')
    parser.add_argument('--split_len', type=int, default=2)
    parser.add_argument('--d_l_comp', type=int, default=768)
    parser.add_argument('--w_l2s_flag', type=int, default=0, choices=[0, 1])
    parser.add_argument('--w_l2s_v', type=float, default=0.0001)
    parser.add_argument('--revin_flag', type=int, default=0, choices=[0, 1])
    parser.add_argument('--ln', type=int, default=0)
    parser.add_argument('--mlp', type=int, default=0)
    parser.add_argument('--weight', type=float, default=0.0)

    # FSCA multi-scale additions copied from the few-shot implementation.
    parser.add_argument('--multiscale_factors', type=float, nargs='+',
                        default=[1.0, 0.5, 0.25])
    parser.add_argument('--pyramid_fusion', type=int, default=1, choices=[0, 1])
    parser.add_argument('--ms_dynamic_edge_weight', type=int, default=1, choices=[0, 1])
    parser.add_argument('--ms_fusion_dropout', type=float, default=0.05)
    parser.add_argument('--ms_extra_scale_init', type=float, default=0.005)
    parser.add_argument('--gnn_residual_init', type=float, default=0.1)

    # Optimization.
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--optimizer', type=str, default='adamw',
                        choices=['adam', 'adamw'])
    parser.add_argument('--weight_decay', type=float, default=0.001)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--loss', type=str, default='SMAPE',
                        choices=['MSE', 'MAPE', 'MASE', 'SMAPE'])
    parser.add_argument('--lradj', type=str, default='COS',
                        choices=['COS', 'TST', 'type1', 'type2', 'type6', 'type7'])
    parser.add_argument('--tmax', type=int, default=10)
    parser.add_argument('--eta_min', type=float, default=1e-8)
    parser.add_argument('--pct_start', type=float, default=0.2)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--percent', type=int, default=100)

    # Runtime and logging.
    parser.add_argument('--use_gpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test_flag', type=int, default=0, choices=[0, 1])
    parser.add_argument('--wandb_flag', type=int, default=0, choices=[0, 1])
    parser.add_argument('--offline', type=int, default=0, choices=[0, 1])
    parser.add_argument('--wd_project', type=str, default='fsca-m4-shortterm-plus')
    parser.add_argument('--des', type=str, default='Exp')

    return parser


def parse_layer_config(args, parser):
    parts = args.layer_index.split('*')
    if not parts or not parts[0]:
        parser.error('--layer_index must start with the GPT layer count, e.g. 4*0*0')
    try:
        args.gpt_layers = int(parts[0])
        args.gnn_layer_index = (
            [int(value) for value in parts[1].split('_')]
            if len(parts) > 1 and parts[1] else []
        )
        args.l_gnn_layer_index = (
            [int(value) for value in parts[2].split('_')]
            if len(parts) > 2 and parts[2] else []
        )
        patch_values = [int(value) for value in args.patch_size_stride.split()]
    except ValueError as exc:
        parser.error('Invalid --layer_index or --patch_size_stride: {}'.format(exc))

    if len(parts) > 3:
        parser.error('--layer_index accepts at most three *-separated sections')
    if len(patch_values) != 2:
        parser.error('--patch_size_stride requires exactly two integers')

    args.gnn_layer_index_str = '_'.join(map(str, args.gnn_layer_index))
    args.l_gnn_layer_index_str = '_'.join(map(str, args.l_gnn_layer_index))
    args.patch_size, args.stride = patch_values


def resolve_m4_config(args, parser):
    if args.aggregate_only:
        if args.seasonal_patterns != 'Others':
            parser.error('--aggregate_only=1 requires --seasonal_patterns=Others')
        aggregate_path = args.aggregate_results_path or args.shared_results_path
        if not aggregate_path:
            parser.error(
                '--aggregate_results_path is required for Others aggregation'
            )
        required_files = [
            os.path.join(args.root_path, 'M4-info.csv'),
            os.path.join(args.root_path, 'training.npz'),
            os.path.join(args.root_path, 'test.npz'),
            os.path.join(args.root_path, 'submission-Naive2.csv'),
        ] + [
            os.path.join(aggregate_path, '{}_forecast.csv'.format(group_name))
            for group_name in ['Weekly', 'Daily', 'Hourly']
        ]
        missing_files = [path for path in required_files if not os.path.isfile(path)]
        if missing_files:
            parser.error(
                'Missing file(s) required for Others: {}'.format(
                    ', '.join(missing_files)
                )
            )
        return

    if args.seasonal_patterns == 'Others':
        parser.error(
            'Others is an aggregate, not a trainable M4 subset. '
            'Train Weekly, Daily and Hourly separately, then use --aggregate_only=1.'
        )

    args.gpt2_path = resolve_gpt2_path(args.gpt2_path)
    args.pred_len = M4Meta.horizons_map[args.seasonal_patterns]
    args.seq_len = 2 * args.pred_len
    args.label_len = args.pred_len
    args.frequency_map = M4Meta.frequency_map[args.seasonal_patterns]

    required_files = [
        os.path.join(args.root_path, 'M4-info.csv'),
        os.path.join(args.root_path, '{}-train.csv'.format(args.seasonal_patterns)),
        os.path.join(args.root_path, '{}-test.csv'.format(args.seasonal_patterns)),
        os.path.join(args.root_path, 'submission-Naive2.csv'),
    ]
    missing_files = [path for path in required_files if not os.path.isfile(path)]
    has_cache = (
        os.path.isfile(os.path.join(args.root_path, 'training.npz'))
        and os.path.isfile(os.path.join(args.root_path, 'test.npz'))
    )
    missing_series_files = missing_files[1:3]
    missing_non_series_files = [path for path in missing_files if path not in missing_series_files]
    if missing_non_series_files or (missing_series_files and not has_cache):
        parser.error('Missing M4 data file(s): {}'.format(', '.join(missing_files)))

    if args.patch_size <= 0 or args.stride <= 0:
        parser.error('Patch size and stride must be positive')
    if args.patch_size > args.seq_len:
        parser.error(
            'Patch size {} exceeds the resolved {} input length {}'.format(
                args.patch_size, args.seasonal_patterns, args.seq_len
            )
        )
    if args.model in {'FSCA', 'LDMPG-Net', 'GPT4TS'}:
        if args.d_model != 768:
            parser.error('{} uses GPT-2 embeddings and requires --d_model=768'.format(args.model))
        if not 0 < args.d_ff <= args.d_model:
            parser.error('--d_ff must be in [1, 768] for {}'.format(args.model))
        if args.offline and not os.path.isdir(args.gpt2_path):
            parser.error(
                '--offline=1 requires a local --gpt2_path directory. '
                'Resolved value: {}. Set GPT2_PATH to the local GPT-2 directory, '
                'or use --offline=0 --gpt2_path=gpt2 to allow downloading.'.format(
                    args.gpt2_path)
            )
    if args.model in {'FSCA', 'LDMPG-Net'}:
        if not args.is_gpt or not args.pretrain:
            parser.error('{} currently requires --is_gpt=1 and --pretrain=1'.format(args.model))
        if not 0 < args.d_l_comp <= args.d_model:
            parser.error('--d_l_comp must be in [1, 768] for {}'.format(args.model))
        patch_count = (args.seq_len - args.patch_size) // args.stride + 2
        if not 0 < args.split_len <= patch_count:
            parser.error('--split_len must be between 1 and {}'.format(patch_count))
    if args.model == 'LDMPG-Net' and not args.multiscale_factors:
        parser.error('--multiscale_factors cannot be empty')


def configure_runtime(args):
    if args.offline:
        os.environ['WANDB_MODE'] = 'offline'

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.use_gpu = bool(args.use_gpu and torch.cuda.is_available())
    if args.use_multi_gpu and not args.use_gpu:
        args.use_multi_gpu = False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        args.device_ids = [int(device_id) for device_id in args.devices.split(',')]
        args.gpu = args.device_ids[0]


def experiment_group_name(args):
    fine_layers = args.gnn_layer_index_str or 'none'
    coarse_layers = args.l_gnn_layer_index_str or 'none'
    return (
        '{model}_m4_sl{seq_len}_pl{pred_len}_ps{patch_size}_st{stride}'
        '_df{d_ff}_gl{gpt_layers}_{fine}_{coarse}_lr{learning_rate}'
        '_b{batch_size}_ms{scales}'
    ).format(
        model=args.model,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        patch_size=args.patch_size,
        stride=args.stride,
        d_ff=args.d_ff,
        gpt_layers=args.gpt_layers,
        fine=fine_layers,
        coarse=coarse_layers,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        scales='-'.join(str(value) for value in args.multiscale_factors),
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    parse_layer_config(args, parser)
    resolve_m4_config(args, parser)

    if args.aggregate_only:
        aggregate_path = args.aggregate_results_path or args.shared_results_path
        metrics = M4Summary(
            aggregate_path,
            args.root_path,
        ).evaluate_special('Others')
        smapes, owas, mapes, mases, naive_smapes, naive_mases = metrics
        print('M4 Others (Weekly + Daily + Hourly)')
        print('smape:', smapes)
        print('mape:', mapes)
        print('mase:', mases)
        print('owa:', owas)
        print('naive2_smapes:', naive_smapes)
        print('naive2_mases:', naive_mases)
        return

    configure_runtime(args)

    print('Args in experiment:')
    print(args)
    print('Resolved GPT-2 source:', args.gpt2_path)

    if not args.is_training:
        if not args.checkpoint_path:
            parser.error('--checkpoint_path is required when --is_training=0')
        args.it_fname = os.path.join(
            'evaluation',
            '{}_{}'.format(args.model, args.seasonal_patterns),
        )
        if args.wandb_flag:
            run = wandb.init(
                project=args.wd_project,
                name='eval_{}'.format(args.seasonal_patterns),
                config=vars(args),
            )
        else:
            run = wandb.init(mode='disabled')
        try:
            exp = Exp_Short_Term_Forecast(args)
            exp.test(args.seasonal_patterns, checkpoint_path=args.checkpoint_path)
            exp.test_metric(args.seasonal_patterns)
        finally:
            run.finish()
        return

    group_name = experiment_group_name(args)
    for iteration in range(args.itr):
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        run_suffix = uuid.uuid4().hex[:6]
        args.it_fname = os.path.join(
            args.wd_project,
            '{}_{}'.format(group_name, args.seasonal_patterns),
            'seed-{}-itr-{}'.format(args.seed, iteration),
            '{}_{}'.format(timestamp, run_suffix),
        )

        if args.wandb_flag:
            run = wandb.init(
                project=args.wd_project,
                name='{}_seed{}_it{}'.format(args.seasonal_patterns, args.seed, iteration),
                group=group_name,
                config=vars(args),
            )
        else:
            run = wandb.init(mode='disabled')

        try:
            exp = Exp_Short_Term_Forecast(args)
            print('>>>>>>> start training: {} >>>>>>>'.format(args.seasonal_patterns))
            exp.train(args.seasonal_patterns)
            print('>>>>>>> testing: {} <<<<<<<'.format(args.seasonal_patterns))
            exp.test(args.seasonal_patterns)
            print('>>>>>>> metrics: {} <<<<<<<'.format(args.seasonal_patterns))
            exp.test_metric(args.seasonal_patterns)
        finally:
            run.finish()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
