import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
import wandb

from data_provider.data_factory import data_provider
from data_provider.m4 import M4Meta
from exp.exp_basic import Exp_Basic
from utils.losses import mape_loss, mase_loss, smape_loss
from utils.m4_summary import M4Summary
from utils.tools import EarlyStopping, adjust_learning_rate, visual


warnings.filterwarnings('ignore')


class Exp_Short_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Short_Term_Forecast, self).__init__(args)

    def _build_model(self):
        if self.args.data == 'm4':
            self.args.pred_len = M4Meta.horizons_map[self.args.seasonal_patterns]
            self.args.seq_len = 2 * self.args.pred_len
            self.args.label_len = self.args.pred_len
            self.args.frequency_map = M4Meta.frequency_map[self.args.seasonal_patterns]

        model_class = self.model_dict[self.args.model]
        if self.args.model in {'FSCA', 'LDMPG-Net'}:
            model = model_class(self.args, self.device).float()
        else:
            model = model_class(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        trainable_params = [
            parameter for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if self.args.optimizer == 'adam':
            optimizer = optim.Adam(
                trainable_params,
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
            print(
                'Adam trainable parameters: total={} weight_decay={}'.format(
                    sum(parameter.numel() for parameter in trainable_params),
                    self.args.weight_decay,
                )
            )
            return optimizer

        decay_params = []
        no_decay_params = []
        for parameter_name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if (
                parameter.ndim <= 1
                or parameter_name.endswith('.bias')
                or 'wpe' in parameter_name
            ):
                no_decay_params.append(parameter)
            else:
                decay_params.append(parameter)

        optimizer = optim.AdamW(
            [
                {
                    'name': 'decay',
                    'params': decay_params,
                    'weight_decay': self.args.weight_decay,
                },
                {
                    'name': 'no_decay',
                    'params': no_decay_params,
                    'weight_decay': 0.0,
                },
            ],
            lr=self.args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        print(
            'AdamW trainable parameters: decay={} no_decay={} weight_decay={}'.format(
                sum(parameter.numel() for parameter in decay_params),
                sum(parameter.numel() for parameter in no_decay_params),
                self.args.weight_decay,
            )
        )
        return optimizer

    def _select_criterion(self):
        criteria = {
            'MSE': nn.MSELoss(),
            'MAPE': mape_loss(),
            'MASE': mase_loss(),
            'SMAPE': smape_loss(),
        }
        return criteria[self.args.loss]

    def _select_scheduler(self, optimizer, train_steps):
        if self.args.lradj == 'COS':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.args.tmax),
                eta_min=self.args.eta_min,
            )
        if self.args.lradj == 'TST':
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer=optimizer,
                steps_per_epoch=max(1, train_steps),
                pct_start=self.args.pct_start,
                epochs=self.args.train_epochs,
                max_lr=self.args.learning_rate,
            )
        return None

    def _forward_model(self, batch_x, iteration=0, dec_inp=None):
        if self.args.model in {'FSCA', 'LDMPG-Net'}:
            return self.model(batch_x, iteration)
        return self.model(batch_x, None, dec_inp, None)

    def _forecast_and_target(self, outputs, batch_y, batch_y_mask):
        feature_index = -1 if self.args.features == 'MS' else 0
        outputs = outputs[:, -self.args.pred_len:, feature_index:]
        batch_y = batch_y[:, -self.args.pred_len:, feature_index:]
        batch_y_mask = batch_y_mask[:, -self.args.pred_len:, feature_index:]
        return outputs, batch_y, batch_y_mask

    def _loss(self, criterion, batch_x, outputs, target, target_mask):
        if self.args.loss == 'MSE':
            squared_error = (outputs - target) ** 2
            denominator = torch.clamp(target_mask.sum(), min=1.0)
            return (squared_error * target_mask).sum() / denominator
        return criterion(
            batch_x[:, :, 0],
            self.args.frequency_map,
            outputs[:, :, 0],
            target[:, :, 0],
            target_mask[:, :, 0],
        )

    def _load_checkpoint(self, checkpoint_path):
        try:
            state_dict = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

    def train(self, setting):
        _, train_loader = self._get_data(flag='train')
        _, vali_loader = self._get_data(flag='val')

        checkpoint_dir = os.path.join(self.args.checkpoints, self.args.it_fname)
        os.makedirs(checkpoint_dir, exist_ok=True)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True,
        )
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler = self._select_scheduler(model_optim, train_steps)
        amp_enabled = bool(self.args.use_amp and self.device.type == 'cuda')
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        time_now = time.time()

        for epoch in range(self.args.train_epochs):
            iteration_count = 0
            train_loss = []
            epoch_time = time.time()
            self.model.train()

            progress = tqdm(enumerate(train_loader), total=train_steps)
            for batch_index, (batch_x, batch_y, batch_x_mask, batch_y_mask) in progress:
                if self.args.test_flag and batch_index > 3:
                    break

                iteration_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_y_mask = batch_y_mask.float().to(self.device)
                dec_inp = torch.zeros_like(
                    batch_y[:, -self.args.pred_len:, :]
                )
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1,
                )

                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    outputs = self._forward_model(
                        batch_x,
                        iteration=epoch,
                        dec_inp=dec_inp,
                    )
                    outputs, target, target_mask = self._forecast_and_target(
                        outputs,
                        batch_y,
                        batch_y_mask,
                    )
                    loss = self._loss(
                        criterion,
                        batch_x,
                        outputs,
                        target,
                        target_mask,
                    )

                train_loss.append(loss.item())
                scaler.scale(loss).backward()
                if self.args.grad_clip > 0:
                    scaler.unscale_(model_optim)
                    torch.nn.utils.clip_grad_norm_(
                        (
                            parameter for parameter in self.model.parameters()
                            if parameter.requires_grad
                        ),
                        max_norm=self.args.grad_clip,
                    )
                scaler.step(model_optim)
                scaler.update()
                if self.args.lradj == 'TST':
                    scheduler.step()

                if (batch_index + 1) % 100 == 0:
                    speed = (time.time() - time_now) / max(1, iteration_count)
                    left_time = speed * (
                        (self.args.train_epochs - epoch) * train_steps - batch_index
                    )
                    print(
                        '\titers: {}, epoch: {} | loss: {:.7f}'.format(
                            batch_index + 1,
                            epoch + 1,
                            loss.item(),
                        )
                    )
                    print(
                        '\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(
                            speed,
                            left_time,
                        )
                    )
                    iteration_count = 0
                    time_now = time.time()

            if not train_loss:
                raise RuntimeError('The M4 training loader produced no batches')

            train_loss_value = float(np.average(train_loss))
            vali_loss = self.vali(train_loader, vali_loader, criterion)
            print('Epoch: {} cost time: {}'.format(epoch + 1, time.time() - epoch_time))
            print(
                'Epoch: {}, Steps: {} | Train Loss: {:.7f} Vali Loss: {:.7f}'.format(
                    epoch + 1,
                    train_steps,
                    train_loss_value,
                    vali_loss,
                )
            )
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss_value,
                'val_loss': vali_loss,
                'lr': model_optim.param_groups[0]['lr'],
            })

            if self.args.lradj == 'COS':
                scheduler.step()
            elif self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, epoch + 1, self.args)

            early_stopping(vali_loss, self.model, checkpoint_dir)
            if early_stopping.early_stop:
                print('Early stopping')
                break

        best_model_path = os.path.join(checkpoint_dir, 'checkpoint.pth')
        self._load_checkpoint(best_model_path)
        return self.model

    def vali(self, train_loader, vali_loader, criterion):
        x, _ = train_loader.dataset.last_insample_window()
        target = np.asarray(vali_loader.dataset.timeseries, dtype=np.float32)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)

        predictions = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(x), self.args.batch_size):
                if self.args.test_flag and start >= self.args.batch_size * 6:
                    break
                batch_x = x[start:start + self.args.batch_size].to(self.device)
                batch_target = torch.tensor(
                    target[start:start + len(batch_x)],
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(-1)
                dec_inp = torch.cat(
                    [
                        batch_x[:, -self.args.label_len:, :],
                        torch.zeros(
                            len(batch_x),
                            self.args.pred_len,
                            batch_x.shape[-1],
                            device=self.device,
                        ),
                    ],
                    dim=1,
                )
                outputs = self._forward_model(batch_x, dec_inp=dec_inp)
                predictions.append(
                    outputs[:, -self.args.pred_len:, :].detach().cpu()
                )

        prediction = torch.cat(predictions, dim=0)
        validation_count = len(prediction)
        target_tensor = torch.tensor(target[:validation_count], dtype=torch.float32)
        target_mask = torch.ones_like(target_tensor)
        if target_tensor.ndim == 2:
            target_tensor = target_tensor.unsqueeze(-1)
            target_mask = target_mask.unsqueeze(-1)
        loss = self._loss(
            criterion,
            x[:validation_count],
            prediction,
            target_tensor,
            target_mask,
        )
        self.model.train()
        return float(loss.item())

    def test(self, setting, checkpoint_path=''):
        _, train_loader = self._get_data(flag='train')
        _, test_loader = self._get_data(flag='test')
        x, _ = train_loader.dataset.last_insample_window()
        target = np.asarray(test_loader.dataset.timeseries, dtype=np.float32)
        ids = np.asarray(test_loader.dataset.ids)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)

        if checkpoint_path:
            print('Loading checkpoint: {}'.format(checkpoint_path))
            self._load_checkpoint(checkpoint_path)

        prediction_batches = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(x), self.args.batch_size):
                if self.args.test_flag and start >= self.args.batch_size * 6:
                    break
                batch_x = x[start:start + self.args.batch_size].to(self.device)
                dec_inp = torch.cat(
                    [
                        batch_x[:, -self.args.label_len:, :],
                        torch.zeros(
                            len(batch_x),
                            self.args.pred_len,
                            batch_x.shape[-1],
                            device=self.device,
                        ),
                    ],
                    dim=1,
                )
                outputs = self._forward_model(batch_x, dec_inp=dec_inp)
                prediction_batches.append(
                    outputs[:, -self.args.pred_len:, :].detach().cpu()
                )
                if start % 1000 == 0:
                    print('Predicted {} / {} series'.format(start, len(x)))

        predictions = torch.cat(prediction_batches, dim=0).numpy()
        evaluation_count = len(predictions)
        target = target[:evaluation_count]
        ids = ids[:evaluation_count]
        x_values = x[:evaluation_count].numpy()
        print('test shape:', predictions.shape)

        visualization_dir = os.path.join(
            self.args.test_results_path,
            self.args.it_fname,
        )
        os.makedirs(visualization_dir, exist_ok=True)
        sample_step = max(1, evaluation_count // 10)
        for sample_index in range(0, evaluation_count, sample_step):
            ground_truth = np.concatenate(
                (x_values[sample_index, :, 0], target[sample_index]),
                axis=0,
            )
            prediction = np.concatenate(
                (x_values[sample_index, :, 0], predictions[sample_index, :, 0]),
                axis=0,
            )
            visual(
                ground_truth,
                prediction,
                os.path.join(visualization_dir, '{}.pdf'.format(sample_index)),
            )
            if sample_index // sample_step >= 9:
                break

        result_dir = os.path.join(self.args.results_path, self.args.it_fname)
        os.makedirs(result_dir, exist_ok=True)
        forecasts = pd.DataFrame(
            predictions[:, :, 0],
            columns=['V{}'.format(index + 1) for index in range(self.args.pred_len)],
        )
        forecasts.insert(0, 'id', ids)
        forecast_path = os.path.join(
            result_dir,
            '{}_forecast.csv'.format(self.args.seasonal_patterns),
        )
        forecasts.to_csv(forecast_path, index=False)
        print('Forecasts saved to {}'.format(forecast_path))
        if self.args.shared_results_path:
            shared_result_dir = os.path.abspath(self.args.shared_results_path)
            os.makedirs(shared_result_dir, exist_ok=True)
            shared_forecast_path = os.path.join(
                shared_result_dir,
                '{}_forecast.csv'.format(self.args.seasonal_patterns),
            )
            forecasts.to_csv(shared_forecast_path, index=False)
            print('Shared forecasts saved to {}'.format(shared_forecast_path))
        return forecast_path

    def test_metric(self, setting):
        if self.args.test_flag:
            print('Skipping M4 metrics because --test_flag=1 produced a partial forecast.')
            return None

        result_dir = os.path.join(self.args.results_path, self.args.it_fname)
        summary = M4Summary(result_dir, self.args.root_path)
        metrics = summary.evaluate_special(self.args.seasonal_patterns)
        smape_results, owa_results, mape_results, mase_results, naive_smapes, naive_mases = metrics

        pattern = self.args.seasonal_patterns
        print('smape:', smape_results)
        print('mape:', mape_results)
        print('mase:', mase_results)
        print('owa:', owa_results)
        print('naive2_smapes:', naive_smapes)
        print('naive2_mases:', naive_mases)

        wandb.log({
            'smape': smape_results[pattern],
            'mape': mape_results[pattern],
            'mase': mase_results[pattern],
            'owa': owa_results[pattern],
            'naive2_smape': naive_smapes[pattern],
            'naive2_mase': naive_mases[pattern],
        })
        return metrics
