"""Run the real Qwen4 CLI parser. No model or GPU is needed."""
import subprocess
import sys
import tempfile


def main():
    with tempfile.TemporaryDirectory() as root:
        common = ["--serve", "--max-running", "1", "--lora-root", root, "--conversation-cache-mib", "16",
                  "--conversation-cache-prefault-mib", "4", "--conversation-cache-disk-mib", "32"]
        for args, expected in [
            ("--spec 0", 6),
            ("--spec 1", 6),
            ("--spec 0 --prompt-cache 0", 0),
            ("--spec 0 --prompt-cache 2", 2),
            ("", 0),
            ("--prompt-cache 6", 0),
            ("--spec 4 --prompt-cache 6", 0),
            ("--drafter mtp --spec 4", 0),
            ("--drafter dflash2 --spec 8 --prompt-cache 0", 0),
            ("--drafter mtp --spec 4 --prompt-cache 6", 6),
            ("--prompt-cache 2 --spec 8 --drafter dflash2", 2),
            ("--drafter dmtp --spec 4 --prompt-cache 6", 0),
            ("--drafter mtp --prompt-cache 3 --drafter dmtp", 0),
            ("--drafter dmtp --spec 1", 6),
        ]:
            cmd = [sys.argv[1], "qwen4exp", *common, *args.split()]
            result = subprocess.run(cmd, check=True, text=True, capture_output=True)
            rows = set(result.stdout.splitlines())
            for key, value in [("prompt_cache", expected), ("conversation_cache_disk_mib", 0),
                               ("conversation_cache_mib", 16 if expected else 0),
                               ("conversation_cache_prefault_mib", 4 if expected else 0)]:
                if f"{key}={value}" not in rows:
                    raise AssertionError(f"{args}: expected {key}={value}\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    main()
