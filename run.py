"""
SAG-MoE: Statistics-Guided Expert Weighting for Multivariate Time Series Forecasting

Main training and evaluation script.
"""

import argparse
import torch
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
import random
import numpy as np

if __name__ == '__main__':
    # Set random seed for reproducibility
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='SAG-MoE: Statistics-Guided Expert Weighting for MTSF')

    # Basic configuration
    parser.add_argument('--is_training', type=int, required=True, default=1, help='training (1) or testing (0)')
    parser.add_argument('--model_id', type=str, required=True, default='SAGMoE_test', help='model identifier')
    parser.add_argument('--model', type=str, required=True, default='SAG_Moe',
                        help='model name, options: [SAG_Moe, SAG_Moe_wo_CFAA, SAG_Moe_wo_TSGA, SAG_Moe_wo_SAG, iTransformer]')

    # Data configuration
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data csv file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # Forecasting task configuration
    parser.add_argument('--seq_len', type=int, default=96, help='lookback window length (L)')
    parser.add_argument('--label_len', type=int, default=48, help='start token length (not used in SAG-MoE)')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction horizon (P)')

    # Model architecture
    parser.add_argument('--enc_in', type=int, default=7, help='number of input variables (N)')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size (number of variables)')
    parser.add_argument('--d_model', type=int, default=128, help='hidden feature dimension (D)')
    parser.add_argument('--n_heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--e_layers', type=int, default=2, help='number of SAG-MoE layers')
    parser.add_argument('--d_layers', type=int, default=1, help='number of decoder layers')
    parser.add_argument('--d_ff', type=int, default=256, help='FFN dimension')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    # Optimization configuration
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='number of experiment runs for averaging')
    parser.add_argument('--train_epochs', type=int, default=20, help='training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--des', type=str, default='Exp', help='experiment description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='learning rate adjustment strategy')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # Hardware configuration
    parser.add_argument('--use_gpu', type=bool, default=True, help='use GPU for training')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device id')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple GPUs', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids for multiple GPUs')

    # Additional options
    parser.add_argument('--channel_independence', type=bool, default=False, help='use channel independence mechanism')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--class_strategy', type=str, default='projection', help='projection strategy')
    parser.add_argument('--use_norm', type=int, default=True, help='use normalization and denormalization')
    parser.add_argument('--use_triplet_attn', type=bool, default=False, help='use triplet attention mechanism')

    args = parser.parse_args()
    
    # GPU setup
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('='*70)
    print('SAG-MoE Experiment Configuration:')
    print('='*70)
    print(args)
    print('='*70)

    # Use long-term forecasting experiment
    Exp = Exp_Long_Term_Forecast


    # Training mode
    if args.is_training:
        for ii in range(args.itr):
            # Generate experiment setting string
            setting = '{}_{}_{}_{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                args.des,
                args.class_strategy, ii)

            # Initialize experiment
            exp = Exp(args)
            
            # Training
            print('\n' + '='*70)
            print(f'Starting Training: {setting}')
            print('='*70)
            exp.train(setting)

            # Testing
            print('\n' + '='*70)
            print(f'Testing: {setting}')
            print('='*70)
            exp.test(setting)

            # Prediction (if enabled)
            if args.do_predict:
                print('\n' + '='*70)
                print(f'Predicting: {setting}')
                print('='*70)
                exp.predict(setting, True)

            # Clear GPU cache
            torch.cuda.empty_cache()
            
    # Testing mode
    else:
        ii = 0
        setting = '{}_{}_{}_{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des,
            args.class_strategy, ii)

        exp = Exp(args)
        print('\n' + '='*70)
        print(f'Testing: {setting}')
        print('='*70)
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
