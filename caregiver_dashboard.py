"""Tkinter caregiver dashboard and communication-board editor for EyeComm."""
from __future__ import annotations

import threading
import re
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

from caregiver_store import (
    acknowledge_event,
    get_pending_emergencies,
    get_recent_events,
    resolve_event,
    initialise_store,
)
from board_config import load_pages, save_pages


class CaregiverDashboard:
    MAX_BUTTONS = 6

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("EyeComm - Caregiver Dashboard")
        self.root.geometry("1080x760")
        self.root.minsize(900, 650)
        self._known_emergency_ids = set()
        self._refresh_after_id = None
        self._alarm_stop = threading.Event()
        self._alarm_thread = None
        self.board_pages = load_pages()
        self.selected_page_index = 0
        self.board_items = self.board_pages[self.selected_page_index]["items"]
        self._editing_index = None
        self._build_ui()
        initialise_store()
        self.refresh()
        self.refresh_board_table()
        self._refresh_page_selector()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        header = ttk.Frame(self.root, padding=(18, 14))
        header.pack(fill="x")
        ttk.Label(header, text="EYECOMM CAREGIVER", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            header,
            text="Patient monitoring and communication-board customisation",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=18, pady=(0, 12))

        self.monitor_tab = ttk.Frame(self.tabs, padding=12)
        self.editor_tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.monitor_tab, text="Patient Monitoring")
        self.tabs.add(self.editor_tab, text="Communication Board Editor")

        self._build_monitor_tab()
        self._build_editor_tab()

    def _build_monitor_tab(self):
        status_frame = ttk.LabelFrame(self.monitor_tab, text="Patient status", padding=12)
        status_frame.pack(fill="x", pady=(0, 10))
        self.status_label = ttk.Label(
            status_frame,
            text="Patient monitoring is active when the patient application is running.",
            font=("Segoe UI", 10),
        )
        self.status_label.pack(anchor="w")

        emergency_frame = ttk.LabelFrame(self.monitor_tab, text="Emergency requests", padding=12)
        emergency_frame.pack(fill="x", pady=(0, 10))
        self.emergency_label = ttk.Label(
            emergency_frame,
            text="No unacknowledged emergency requests.",
            font=("Segoe UI", 11, "bold"),
        )
        self.emergency_label.pack(anchor="w")
        self.pending_list = tk.Listbox(emergency_frame, height=3, font=("Segoe UI", 10))
        self.pending_list.pack(fill="x", pady=(8, 4))
        actions = ttk.Frame(emergency_frame)
        actions.pack(fill="x")
        ttk.Button(
            actions, text="Acknowledge selected emergency",
            command=self.acknowledge_selected
        ).pack(side="left")
        ttk.Button(
            actions, text="Mark selected as resolved",
            command=self.resolve_selected
        ).pack(side="left", padx=(8, 0))
        self.pending_event_ids = []
        history_frame = ttk.LabelFrame(
            self.monitor_tab, text="Patient communication history", padding=10
        )
        history_frame.pack(fill="both", expand=True)

        columns = ("time", "type", "label", "spoken", "status")
        self.tree = ttk.Treeview(history_frame, columns=columns, show="headings", height=15)
        for column, title, width, anchor in [
            ("time", "Time", 155, "w"),
            ("type", "Type", 100, "center"),
            ("label", "Selected word", 110, "center"),
            ("spoken", "Spoken phrase", 360, "w"),
            ("status", "Status", 120, "center"),
        ]:
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, anchor=anchor)

        scrollbar = ttk.Scrollbar(history_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        ttk.Button(self.monitor_tab, text="Refresh now", command=self.refresh).pack(
            anchor="w", pady=(8, 0)
        )

    def _build_editor_tab(self):
        intro = ttk.Label(
            self.editor_tab,
            text=(
                "Manage multiple communication pages and customise the patient's words. "
                "The patient can move between pages using eye navigation and an intentional blink."
            ),
            wraplength=950,
        )
        intro.pack(anchor="w", pady=(0, 8))

        limit = ttk.Label(
            self.editor_tab,
            text="Each page supports up to 6 word buttons. Previous/Next Page controls are added automatically. Emergency-category buttons require confirmation.",
            foreground="#8a4b08",
        )
        limit.pack(anchor="w", pady=(0, 10))

        page_frame = ttk.LabelFrame(
            self.editor_tab, text="Communication pages", padding=8
        )
        page_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(page_frame, text="Selected page:").pack(side="left")
        self.page_var = tk.StringVar()
        self.page_combo = ttk.Combobox(
            page_frame,
            textvariable=self.page_var,
            state="readonly",
            width=28,
        )
        self.page_combo.pack(side="left", padx=(8, 12))
        self.page_combo.bind("<<ComboboxSelected>>", self.on_page_change)
        ttk.Button(page_frame, text="Add page", command=self.add_page).pack(side="left", padx=3)
        ttk.Button(page_frame, text="Rename page", command=self.rename_page).pack(side="left", padx=3)
        ttk.Button(page_frame, text="Delete page", command=self.delete_page).pack(side="left", padx=3)

        list_frame = ttk.LabelFrame(self.editor_tab, text="Buttons on selected page", padding=8)
        list_frame.pack(fill="both", expand=True, pady=(0, 10))

        columns = ("label", "phrase", "category", "action")
        self.board_tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=8)
        for column, title, width in [
            ("label", "Button label", 140),
            ("phrase", "Spoken phrase", 480),
            ("category", "Category", 150),
            ("action", "Action", 100),
        ]:
            self.board_tree.heading(column, text=title)
            self.board_tree.column(column, width=width, anchor="w")
        self.board_tree.pack(side="left", fill="both", expand=True)
        board_scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.board_tree.yview)
        self.board_tree.configure(yscrollcommand=board_scroll.set)
        board_scroll.pack(side="right", fill="y")
        self.board_tree.bind("<<TreeviewSelect>>", self.on_board_select)

        form = ttk.LabelFrame(self.editor_tab, text="Button details", padding=12)
        form.pack(fill="x")

        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Button label (max 18 characters)").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.label_var = tk.StringVar()
        self.label_entry = ttk.Entry(form, textvariable=self.label_var, width=28)
        self.label_entry.grid(row=0, column=1, sticky="ew", pady=5)

        ttk.Label(form, text="Spoken phrase").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.phrase_var = tk.StringVar()
        self.phrase_entry = ttk.Entry(form, textvariable=self.phrase_var)
        self.phrase_entry.grid(row=1, column=1, sticky="ew", pady=5)

        ttk.Label(form, text="Category").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.category_var = tk.StringVar(value="Basic")
        self.category_combo = ttk.Combobox(
            form,
            textvariable=self.category_var,
            values=("Basic", "Needs", "Physical", "Emotions", "Emergency", "Controls"),
            state="normal",
        )
        self.category_combo.grid(row=2, column=1, sticky="ew", pady=5)

        ttk.Label(form, text="Action").grid(
            row=3, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.action_var = tk.StringVar(value="speak")
        self.action_combo = ttk.Combobox(
            form,
            textvariable=self.action_var,
            values=("speak", "clear"),
            state="readonly",
        )
        self.action_combo.grid(row=3, column=1, sticky="ew", pady=5)
        self.action_combo.bind("<<ComboboxSelected>>", self.on_action_changed)

        controls = ttk.Frame(form)
        controls.grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Button(controls, text="Add new button", command=self.add_button).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Update selected", command=self.update_button).pack(side="left", padx=6)
        ttk.Button(controls, text="Delete selected", command=self.delete_button).pack(side="left", padx=6)
        ttk.Button(controls, text="Clear form", command=self.clear_form).pack(side="left", padx=6)
        ttk.Button(controls, text="Save changes", command=self.save_changes).pack(side="left", padx=6)

        self.editor_status = ttk.Label(self.editor_tab, text="Changes are saved to communication_words.json.")
        self.editor_status.pack(anchor="w", pady=(8, 0))

    def _refresh_page_selector(self):
        titles = [page["title"] for page in self.board_pages]
        self.page_combo["values"] = titles
        if self.board_pages:
            self.selected_page_index = max(0, min(self.selected_page_index, len(self.board_pages) - 1))
            self.page_var.set(self.board_pages[self.selected_page_index]["title"])

    def on_page_change(self, _event=None):
        title = self.page_var.get()
        for index, page in enumerate(self.board_pages):
            if page["title"] == title:
                self.selected_page_index = index
                self.board_items = page["items"]
                self._editing_index = None
                self.refresh_board_table()
                self.clear_form()
                self.editor_status.config(text=f"Editing page: {page['title']}. Save changes to apply them.")
                return

    def add_page(self):
        title = simpledialog.askstring(
            "Add communication page",
            "Enter a name for the new page (maximum 32 characters):",
            parent=self.root,
        )
        if title is None:
            return
        title = title.strip()
        if not title:
            messagebox.showwarning("EyeComm", "Enter a page name.")
            return
        if len(title) > 32:
            messagebox.showwarning("EyeComm", "Page name must be 32 characters or fewer.")
            return
        if any(page["title"].casefold() == title.casefold() for page in self.board_pages):
            messagebox.showwarning("EyeComm", "A page with that name already exists.")
            return

        page_id = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "page"
        existing_ids = {page["id"] for page in self.board_pages}
        base_id = page_id
        suffix = 2
        while page_id in existing_ids:
            page_id = f"{base_id}_{suffix}"
            suffix += 1

        new_page = {
            "id": page_id,
            "title": title,
            "items": [
                {"label": "YES", "spoken_phrase": "Yes", "category": "Basic", "action": "speak"}
            ],
        }
        self.board_pages.append(new_page)
        self.selected_page_index = len(self.board_pages) - 1
        self.board_items = new_page["items"]
        self._refresh_page_selector()
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(text=f"Page '{title}' added. Add buttons and click Save changes.")

    def rename_page(self):
        if not self.board_pages:
            return
        current = self.board_pages[self.selected_page_index]
        title = simpledialog.askstring(
            "Rename communication page",
            "Enter the new page name:",
            initialvalue=current["title"],
            parent=self.root,
        )
        if title is None:
            return
        title = title.strip()
        if not title:
            messagebox.showwarning("EyeComm", "Page name cannot be empty.")
            return
        if len(title) > 32:
            messagebox.showwarning("EyeComm", "Page name must be 32 characters or fewer.")
            return
        if any(
            index != self.selected_page_index and page["title"].casefold() == title.casefold()
            for index, page in enumerate(self.board_pages)
        ):
            messagebox.showwarning("EyeComm", "A page with that name already exists.")
            return
        current["title"] = title
        self._refresh_page_selector()
        self.editor_status.config(text=f"Page renamed to '{title}'. Click Save changes to apply it.")

    def delete_page(self):
        if len(self.board_pages) <= 1:
            messagebox.showinfo("EyeComm", "At least one communication page must remain.")
            return
        page = self.board_pages[self.selected_page_index]
        if not messagebox.askyesno(
            "Delete communication page",
            f"Delete the '{page['title']}' page and all its buttons?",
            parent=self.root,
        ):
            return
        self.board_pages.pop(self.selected_page_index)
        self.selected_page_index = min(self.selected_page_index, len(self.board_pages) - 1)
        self.board_items = self.board_pages[self.selected_page_index]["items"]
        self._refresh_page_selector()
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(text="Page deleted in the editor. Click Save changes to apply it.")

    def on_action_changed(self, _event=None):
        if self.action_var.get().lower() == "clear":
            self.phrase_var.set("")
            self.phrase_entry.configure(state="disabled")
        else:
            self.phrase_entry.configure(state="normal")

    def on_board_select(self, _event=None):
        selection = self.board_tree.selection()
        if not selection:
            return
        index = int(self.board_tree.item(selection[0], "tags")[0])
        item = self.board_items[index]
        self._editing_index = index
        self.label_var.set(item["label"])
        self.phrase_var.set(item["spoken_phrase"])
        self.category_var.set(item["category"])
        self.action_var.set(item["action"])
        self.on_action_changed()

    def _form_item(self):
        label = self.label_var.get().strip().upper()
        phrase = self.phrase_var.get().strip()
        category = self.category_var.get().strip() or "General"
        action = self.action_var.get().strip().lower()
        if not label:
            raise ValueError("Enter a button label.")
        if len(label) > 18:
            raise ValueError("Button label must be 18 characters or fewer.")
        if action not in ("speak", "clear"):
            raise ValueError("Choose either speak or clear.")
        if action == "speak" and not phrase:
            raise ValueError("Enter the spoken phrase.")
        if action == "clear":
            phrase = ""
        return {
            "label": label,
            "spoken_phrase": phrase,
            "category": category,
            "action": action,
        }

    def add_button(self):
        try:
            item = self._form_item()
        except ValueError as exc:
            messagebox.showwarning("EyeComm", str(exc))
            return
        if len(self.board_items) >= self.MAX_BUTTONS:
            messagebox.showwarning(
                "EyeComm",
                "Each communication page supports up to 6 buttons. "
                "Select another page or remove a button before adding another.",
            )
            return
        if any(existing["label"] == item["label"] for existing in self.board_items):
            messagebox.showwarning("EyeComm", "Button labels must be unique.")
            return
        self.board_items.append(item)
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(text="New button added in the editor. Click Save changes to apply it.")

    def update_button(self):
        if self._editing_index is None:
            messagebox.showinfo("EyeComm", "Select a button to update.")
            return
        try:
            item = self._form_item()
        except ValueError as exc:
            messagebox.showwarning("EyeComm", str(exc))
            return
        if any(
            i != self._editing_index and existing["label"] == item["label"]
            for i, existing in enumerate(self.board_items)
        ):
            messagebox.showwarning("EyeComm", "Button labels must be unique.")
            return
        self.board_items[self._editing_index] = item
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(text="Button updated in the editor. Click Save changes to apply it.")

    def delete_button(self):
        if self._editing_index is None:
            messagebox.showinfo("EyeComm", "Select a button to delete.")
            return
        item = self.board_items[self._editing_index]
        if not messagebox.askyesno("Delete button", f"Remove '{item['label']}' from the patient board?"):
            return
        self.board_items.pop(self._editing_index)
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(text="Button removed in the editor. Click Save changes to apply it.")

    def clear_form(self):
        self._editing_index = None
        self.label_var.set("")
        self.phrase_var.set("")
        self.category_var.set("Basic")
        self.action_var.set("speak")
        self.phrase_entry.configure(state="normal")
        for selected in self.board_tree.selection():
            self.board_tree.selection_remove(selected)

    def refresh_board_table(self):
        for row in self.board_tree.get_children():
            self.board_tree.delete(row)
        for index, item in enumerate(self.board_items):
            row = self.board_tree.insert(
                "", "end",
                values=(item["label"], item["spoken_phrase"], item["category"], item["action"]),
                tags=(str(index),),
            )

    def save_changes(self):
        selected_page_id = self.board_pages[self.selected_page_index]["id"]
        try:
            save_pages(self.board_pages)
            self.board_pages = load_pages()
            self.selected_page_index = next(
                (
                    index for index, page in enumerate(self.board_pages)
                    if page["id"] == selected_page_id
                ),
                0,
            )
            self.board_items = self.board_pages[self.selected_page_index]["items"]
        except Exception as exc:
            messagebox.showerror("EyeComm", f"Could not save communication pages:\n{exc}")
            return
        self._refresh_page_selector()
        self.refresh_board_table()
        self.clear_form()
        self.editor_status.config(
            text="Saved. The running patient app will reload the updated pages automatically."
        )
        messagebox.showinfo(
            "EyeComm",
            "Communication pages saved successfully. The running patient app will detect the update.",
        )

    def _start_alarm(self):
        if self._alarm_thread and self._alarm_thread.is_alive():
            return
        self._alarm_stop.clear()

        def alarm_loop():
            try:
                import winsound
                while not self._alarm_stop.is_set():
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                    self._alarm_stop.wait(2.0)
            except Exception:
                while not self._alarm_stop.is_set():
                    print("\a", end="", flush=True)
                    self._alarm_stop.wait(2.0)

        self._alarm_thread = threading.Thread(target=alarm_loop, daemon=True)
        self._alarm_thread.start()

    def _stop_alarm(self):
        self._alarm_stop.set()

    def _selected_pending_event_id(self):
        # First, check the dedicated pending-emergency list at the top.
        selected = self.pending_list.curselection()
        if selected:
            index = selected[0]
            if 0 <= index < len(self.pending_event_ids):
                return self.pending_event_ids[index]

        # Also accept a pending emergency selected in the communication-history
        # table at the bottom. Messages and already-acknowledged emergencies
        # are deliberately rejected because they are no longer pending.
        history_selection = self.tree.selection()
        if history_selection:
            tags = self.tree.item(history_selection[0], "tags")
            if tags:
                try:
                    event_id = int(tags[0])
                except (TypeError, ValueError):
                    event_id = None
                if event_id in self.pending_event_ids:
                    return event_id

        return None

    def acknowledge_selected(self):
        event_id = self._selected_pending_event_id()
        if event_id is None:
            messagebox.showinfo("EyeComm", "Select a pending emergency request first.")
            return
        try:
            acknowledge_event(event_id)
        except Exception as exc:
            messagebox.showerror("EyeComm", f"Could not acknowledge request: {exc}")
            return
        self.refresh()

    def resolve_selected(self):
        event_id = self._selected_pending_event_id()
        if event_id is None:
            messagebox.showinfo("EyeComm", "Select a pending emergency request first.")
            return
        if not messagebox.askyesno(
            "Resolve emergency",
            "Confirm that the patient's request has been attended to?"
        ):
            return
        try:
            resolve_event(event_id)
        except Exception as exc:
            messagebox.showerror("EyeComm", f"Could not resolve request: {exc}")
            return
        self.refresh()

    def refresh(self):
        # Keep the selected pending request before rebuilding the list.
        selected_pending_id = None
        current_pending_selection = self.pending_list.curselection()
        if current_pending_selection:
            selected_index = current_pending_selection[0]
            if 0 <= selected_index < len(self.pending_event_ids):
                selected_pending_id = self.pending_event_ids[selected_index]

        # Cancel the previous scheduled refresh so button-triggered refreshes
        # do not accidentally create multiple recurring refresh loops.
        if self._refresh_after_id is not None:
            try:
                self.root.after_cancel(self._refresh_after_id)
            except tk.TclError:
                pass
            self._refresh_after_id = None

        try:
            events = get_recent_events(150)
            pending = get_pending_emergencies()
        except Exception as exc:
            self.status_label.config(text=f"Database unavailable: {exc}")
            self._refresh_after_id = self.root.after(1500, self.refresh)
            return

        self.status_label.config(
            text=f"Monitoring local patient record • {len(events)} recent event(s)"
        )

        pending_ids = {item["id"] for item in pending}
        self.pending_list.delete(0, tk.END)
        self.pending_event_ids = []
        for pending_event in pending:
            display_time = pending_event["created_at"].replace("T", " ")
            self.pending_event_ids.append(pending_event["id"])
            display_text = (
                f"#{pending_event['id']}  {display_time}  "
                f"{pending_event['label']}: {pending_event['spoken_phrase']}"
            )
            self.pending_list.insert(tk.END, display_text)

        # Restore the same pending request after refreshing the list.
        if selected_pending_id in self.pending_event_ids:
            restored_index = self.pending_event_ids.index(selected_pending_id)
            self.pending_list.selection_set(restored_index)
            self.pending_list.activate(restored_index)

        if pending_ids - self._known_emergency_ids:
            self._start_alarm()
        if not pending_ids:
            self._stop_alarm()
        self._known_emergency_ids = pending_ids

        if pending:
            self.emergency_label.config(
                text=f"URGENT: {len(pending)} emergency request(s) awaiting caregiver acknowledgement.",
                foreground="#b00020",
            )
        else:
            self.emergency_label.config(
                text="No unacknowledged emergency requests.",
                foreground="#176b36",
            )

        selected = self.tree.selection()
        selected_id = (
            self.tree.item(selected[0], "tags")[0]
            if selected and self.tree.item(selected[0], "tags") else None
        )
        for child in self.tree.get_children():
            self.tree.delete(child)

        for event in events:
            created = event["created_at"].replace("T", " ")
            event_type = "EMERGENCY" if event["event_type"] == "emergency" else "Message"
            status = event["status"].capitalize()
            row_id = self.tree.insert(
                "", "end",
                values=(created, event_type, event["label"], event["spoken_phrase"], status),
                tags=(str(event["id"]),),
            )
            if event["event_type"] == "emergency" and event["status"] == "new":
                self.tree.item(row_id, tags=(str(event["id"]), "urgent"))
        self.tree.tag_configure("urgent", foreground="#b00020")

        if selected_id:
            for child in self.tree.get_children():
                tags = self.tree.item(child, "tags")
                if tags and tags[0] == selected_id:
                    self.tree.selection_set(child)
                    break

        self._refresh_after_id = self.root.after(1200, self.refresh)

    def close(self):
        self._stop_alarm()
        if self._refresh_after_id is not None:
            try:
                self.root.after_cancel(self._refresh_after_id)
            except tk.TclError:
                pass
            self._refresh_after_id = None
        self.root.destroy()


def main():
    root = tk.Tk()
    CaregiverDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
