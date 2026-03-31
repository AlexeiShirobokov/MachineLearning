from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"


def get_excel_file(path: Path):
    try:
        return pd.ExcelFile(path, engine="openpyxl"), "openpyxl"
    except Exception as e:
        raise RuntimeError(f"openpyxl failed for {path.name}: {repr(e)}")


def load_all_tmc_files(
    folder: Path = DATA_DIR,
    sheet_name: str = "TDSheet",
    header_row: int = 8
) -> pd.DataFrame:
    files = sorted(
        p for p in folder.glob("*.xlsx")
        if not p.name.startswith("~$")
    )

    if not files:
        raise FileNotFoundError(f"В папке нет xlsx-файлов: {folder}")

    frames = []
    bad_files = []
    missing_sheet = []

    for path in files:
        try:
            xls, engine = get_excel_file(path)
            with xls:
                if sheet_name in xls.sheet_names:
                    tmp = pd.read_excel(
                        xls,
                        sheet_name=sheet_name,
                        header=header_row
                    )
                    tmp["__source_file__"] = path.name
                    tmp["__engine__"] = engine
                    frames.append(tmp)
                else:
                    missing_sheet.append(path.name)
        except Exception as e:
            bad_files.append({"file": path.name, "error": str(e)})

    if bad_files:
        print("\nНе удалось открыть файлы:")
        for item in bad_files:
            print(f"{item['file']} -> {item['error']}")

    if missing_sheet:
        print("\nНет листа TDSheet в файлах:")
        for fname in missing_sheet:
            print(fname)

    if not frames:
        raise ValueError("Не удалось собрать ни одного DataFrame из файлов.")

    df = pd.concat(frames, ignore_index=True)

    # немного чистим названия колонок
    df.columns = [str(c).strip() for c in df.columns]

    return df


if __name__ == "__main__":
    df = load_all_tmc_files()
    print("Форма:", df.shape)
    print("\nКолонки:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:02d}. {col}")

    print("\nПервые 5 строк:")
    print(df.head())