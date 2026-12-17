from pathlib import Path
import ast
import json
import subprocess

ROOT = Path.cwd()
repo = ROOT / "yolov5"
commit = (ROOT/"repository_commit.txt").read_text().strip()
assert commit == "915bbf294bb74c859f0b41f1c23bc395014ea679"
paths = ("train.py","val.py","utils/general.py","models/experimental.py")
code = {p:subprocess.check_output(["git","show",f"{commit}:{p}"],cwd=repo,text=True) for p in paths}
def change(path,old,new):
    s=code[path]
    assert s.count(old)==1,(path,old,s.count(old))
    code[path]=s.replace(old,new)

t="train.py"
change(t,"import val as validate", "import val as validate\nimport m1_hooks as m1")
change(t,"from utils.dataloaders import create_dataloader", "from m1_hooks import create_dataloader")
change(t,"torch.load(weights, map_location='cpu')","m1.trusted_load(weights, map_location='cpu')")
change(t,"torch.load(last, map_location='cpu')","m1.trusted_load(last, map_location='cpu')")
change(t,"    amp = check_amp(model)  # check AMP","    amp = check_amp(model)\n    assert amp, 'Native AMP compatibility check failed'")
change(t,"    if pretrained:\n        if resume:\n            best_fitness", "    resume_state = ckpt if pretrained and resume else None\n    if pretrained:\n        if resume:\n            best_fitness")
change(t,"                                       rect=True,\n                                       rank=-1,\n                                       workers=workers * 2,\n                                       pad=0.5,","                                       rect=False,\n                                       rank=-1,\n                                       workers=workers * 2,\n                                       pad=0.0,")
change(t,"    callbacks.run('on_train_start')",'''    m1.init_optimizer(model,opt,optimizer,amp,gs,accumulate,save_dir)
    best_epoch = -1
    if resume_state is not None:
        assert start_epoch < epochs and resume_state["dataset_fingerprint"] == m1.MANIFEST["fingerprint"]
        scheduler.load_state_dict(resume_state["scheduler"])
        scaler.load_state_dict(resume_state["scaler"])
        m1.restore_rng(resume_state["rng"])
        last_opt_step = resume_state["last_opt_step"]
        best_epoch = resume_state["best_epoch"]
        m1.BATCH_HISTOGRAM.update(resume_state["scale_histogram"])
        del resume_state
    if m1.BENCHMARK:
        state = m1.capture_rng()
        m1.verify_geometry(save_dir)
        m1.verify_metric()
        m1.restore_rng(state)
        m1.stress(model,train_loader,optimizer,compute_loss,save_dir)
        m1.begin_training()
    callbacks.run('on_train_start')''')
change(t,"        pbar = enumerate(train_loader)",'''        train_loader.generator.manual_seed(opt.seed + epoch)
        val_loader.generator.manual_seed(opt.seed + epoch + 1)
        pbar = enumerate(train_loader)''')
change(t,"sz = random.randrange(imgsz * 0.5, imgsz * 1.5 + gs) // gs * gs  # size","sz = random.choice(m1.SIZES)  # uniformly choose one stride-aligned approved size")
change(t,"            # Backward\n            scaler.scale(loss).backward()",'''            assert torch.isfinite(loss).item(), f"Non-finite batch loss at epoch {epoch}, batch {i}"
            m1.train_batch(imgs.shape[-1],loss_items)
            # Backward
            scaler.scale(loss).backward()''')
change(t,"            # end batch ------------------------------------------------------------------------------------------------","""            if m1.BENCHMARK and i + 1 == m1.BENCH_LIMIT:
                m1.capture_benchmark()
                break
            # end batch ------------------------------------------------------------------------------------------------""")
change(t,"                                                half=amp,","                                                half=False,\n                                                conf_thres=1e-6,\n                                                iou_thres=0.5,\n                                                max_det=100,")
change(t,"            fi = fitness(np.array(results).reshape(1, -1))  # weighted combination of [P, R, mAP@.5, mAP@.5-.95]","            fi = m1.finish_eval(save_dir,epoch,results)\n            m1.epoch_metrics(save_dir,epoch,mloss,lr)")
change(t,"            if fi > best_fitness:\n                best_fitness = fi","            if fi >= best_fitness:\n                best_fitness = fi\n                best_epoch = epoch")
change(t,"                    'model': deepcopy(de_parallel(model)).half(),\n                    'ema': deepcopy(ema.ema).half(),","                    'model': deepcopy(de_parallel(model)).float(),\n                    'ema': deepcopy(ema.ema).float(),")
change(t,"                    'optimizer': optimizer.state_dict(),","""                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'rng': m1.capture_rng(),
                    'last_opt_step': last_opt_step,
                    'best_epoch': best_epoch,
                    'dataset_fingerprint': m1.MANIFEST["fingerprint"],
                    'scale_histogram': dict(m1.BATCH_HISTOGRAM),""")
change(t,"                torch.save(ckpt, last)\n                if best_fitness == fi:\n                    torch.save(ckpt, best)",'''                if m1.BENCHMARK:
                    m1.benchmark_report(ckpt,save_dir,nb,len(val_loader))
                    return results
                m1.save_checkpoint(ckpt, last)
                if best_fitness == fi:
                    m1.save_checkpoint(ckpt, best)
                    m1.write_json(save_dir/"best_model_info.json",{"best_epoch":best_epoch+1,"selection_metric":"common_map","map":fi})''')
change(t,"                strip_optimizer(f)  # strip optimizers","                # Keep resumable, full-precision checkpoints including EMA and optimizer state.")
change(t,"                        model=attempt_load(f, device).half(),\n                        iou_thres=0.65 if is_coco else 0.60,  # best pycocotools at iou 0.65","                        model=attempt_load(f, device, fuse=False).float(),\n                        half=False,\n                        conf_thres=1e-6,\n                        iou_thres=0.5,\n                        max_det=100,")
change(t,"        callbacks.run('on_train_end', last, best, epoch, results)","        m1.finish_eval(save_dir,best_epoch,results,final=True)\n        m1.final_artifacts(save_dir,best_epoch,last,best)\n        callbacks.run('on_train_end', last, best, epoch, results)")
change(t,"        check_git_status()\n        check_requirements()","        # Exact upstream commit and isolated dependency set are verified by the launcher.")

v="val.py"
change(v,"    callbacks.run('on_val_start')","    import m1_hooks as m1\n    assert not half and not augment and not single_cls\n    m1.begin_eval()\n    callbacks.run('on_val_start')")
change(v,"    for batch_i, (im, targets, paths, shapes) in enumerate(pbar):","    for batch_i, (im, targets, paths, shapes) in enumerate(pbar):\n        if m1.BENCHMARK and batch_i == m1.VAL_LIMIT:\n            break")
change(v,"                                        multi_label=True,","                                        multi_label=False,")
change(v,"            if npr == 0:","            m1.record_prediction(pred, path, im[si].shape[1:], shapes[si], labels)\n            if npr == 0:")
g="utils/general.py"
change(g,"    time_limit = 0.5 + 0.05 * bs  # seconds to quit after","    time_limit = float('inf')  # do not leave later images unprocessed at the approved confidence floor")
e="models/experimental.py"
change(e,"        ckpt = torch.load(attempt_download(w), map_location='cpu')  # load","        from m1_hooks import trusted_load\n        ckpt = trusted_load(w, map_location='cpu')")

for p,source in code.items():
    ast.parse(source)
    (repo/p).write_text(source)
with (ROOT/"compatibility_and_protocol.patch").open("w") as f:
    subprocess.run(["git","diff","--",*paths],cwd=repo,stdout=f,check=True)
