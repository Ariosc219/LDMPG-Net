import torch
from torch.utils.data import DataLoader, Sampler


class RotatingWindowStrideSampler(Sampler):
    """Sample one sliding-window offset per epoch to reduce near duplicates."""

    def __init__(self, data_source, stride, shuffle=True):
        self.data_source = data_source
        self.stride = int(stride)
        self.shuffle = bool(shuffle)

    def __len__(self):
        return max(1, len(self.data_source) // self.stride)

    def __iter__(self):
        data_length = len(self.data_source)
        offset_count = min(self.stride, data_length)
        offset = int(torch.randint(offset_count, (1,)).item())
        indices = list(range(offset, data_length, self.stride))[:len(self)]
        if self.shuffle and len(indices) > 1:
            order = torch.randperm(len(indices)).tolist()
            indices = [indices[index] for index in order]
        return iter(indices)



def data_provider(args, flag, drop_last_test=False, train_all=False, train_shuffle=True):
    if args.multi:
        from data_provider.data_loader_mul import (
            Dataset_Custom,
            Dataset_ETT_hour,
            Dataset_ETT_minute,
            Dataset_Pred,
        )
    else:
        from data_provider.data_loader import (
            Dataset_Custom,
            Dataset_ETT_hour,
            Dataset_ETT_minute,
            Dataset_Pred,
        )

    data_dict = {
        'ETTh1': Dataset_ETT_hour,
        'ETTh2': Dataset_ETT_hour,
        'ETTm1': Dataset_ETT_minute,
        'ETTm2': Dataset_ETT_minute,

        'custom_traffic': Dataset_Custom,
        'custom_weather': Dataset_Custom,
        'custom_electricity': Dataset_Custom,
        'custom_illness': Dataset_Custom,
    }   

    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    percent = args.percent
    max_len = args.max_len
    if percent != 100:
        raise ValueError(
            'Long-term forecasting requires percent=100 so the complete '
            'official training split is used.'
        )

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        Data = Dataset_Pred
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = train_shuffle
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        percent=percent,
        max_len=max_len,
        train_all=train_all
    )
    if len(data_set) <= 0:
        raise ValueError(
            '{} split has no valid windows for seq_len={} and pred_len={}.'.format(
                flag, args.seq_len, args.pred_len
            )
        )
    sampler = None
    train_window_stride = int(getattr(args, 'train_window_stride', 1))
    if flag == 'train' and train_window_stride > 1:
        sampler = RotatingWindowStrideSampler(
            data_set,
            stride=train_window_stride,
            shuffle=shuffle_flag,
        )
        shuffle_flag = False
        print(
            'train rotating-window sampler: stride={}, windows_per_epoch={}/{}'.format(
                train_window_stride, len(sampler), len(data_set)
            )
        )

    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        sampler=sampler,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
